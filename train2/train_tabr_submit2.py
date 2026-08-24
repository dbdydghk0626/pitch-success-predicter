"""Train TabR on all train.csv rows and build the submit2 retrieval index."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SUBMIT_DIR = ROOT / "submit2" / "submit"
sys.path.insert(0, str(SUBMIT_DIR))
from tabr_model import TabRModel  # noqa: E402


CAT_COLS = [
    "top_bottom",
    "game_type",
    "base_state",
    "pitcher_id",
    "batter_id",
    "pitcher_hand",
    "batter_hand",
    "pitcher_team_id",
    "batter_team_id",
    "game_dayofweek",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=SUBMIT_DIR / "model")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--candidate-size", type=int, default=8192)
    parser.add_argument("--context-size", type=int, default=96)
    parser.add_argument("--d-main", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--context-dropout", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--index-nlist", type=int, default=2048)
    parser.add_argument("--index-nprobe", type=int, default=48)
    parser.add_argument("--index-pq-m", type=int, default=16)
    parser.add_argument("--index-train-size", type=int, default=150_000)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def categorical_token(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("__MISSING__")


def fit_preprocessor(
    train: pd.DataFrame, features: list[str]
) -> tuple[np.ndarray, np.ndarray, dict]:
    cat_cols = [c for c in CAT_COLS if c in features]
    num_cols = [c for c in features if c not in cat_cols]
    cat_arrays = []
    vocabularies: dict[str, list[str]] = {}
    for col in cat_cols:
        tokens = categorical_token(train[col])
        values = sorted(tokens.unique().tolist())
        vocabularies[col] = values
        mapping = {value: i + 1 for i, value in enumerate(values)}
        cat_arrays.append(tokens.map(mapping).to_numpy(dtype=np.int32))
    x_cat = np.stack(cat_arrays, axis=1)

    x_num = train[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    medians = np.nanmedian(x_num, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    missing = ~np.isfinite(x_num)
    if missing.any():
        x_num[missing] = medians[np.where(missing)[1]]
    means = x_num.mean(axis=0)
    stds = x_num.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    x_num = np.clip((x_num - means) / stds, -12.0, 12.0).astype(np.float32)

    preprocessing = {
        "features": features,
        "categorical_columns": cat_cols,
        "numerical_columns": num_cols,
        "categorical_vocabularies": vocabularies,
        "numerical_medians": medians.tolist(),
        "numerical_means": means.tolist(),
        "numerical_stds": stds.tolist(),
    }
    return x_num, x_cat, preprocessing


class CandidateQueue:
    def __init__(self, size: int, rng: np.random.Generator) -> None:
        self.size = size
        self.rng = rng
        self.queue = np.empty(0, dtype=np.int64)

    def take(self, n: int) -> np.ndarray:
        while len(self.queue) < n:
            self.queue = np.concatenate([self.queue, self.rng.permutation(self.size)])
        result, self.queue = self.queue[:n], self.queue[n:]
        return result


def to_device_batch(
    x_num: np.ndarray,
    x_cat: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = torch.from_numpy(np.asarray(indices, dtype=np.int64)).to(device)
    num = torch.from_numpy(x_num[indices]).to(device, non_blocking=True)
    cat = torch.from_numpy(x_cat[indices]).to(device, dtype=torch.long, non_blocking=True)
    return num, cat, idx


@torch.inference_mode()
def encode_indices(
    model: TabRModel,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 16_384,
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        num, cat, _ = to_device_batch(x_num, x_cat, idx, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            key = model.encode(num, cat)[1]
        output.append(key.float().cpu().numpy())
    return np.concatenate(output)


def train_model(
    args: argparse.Namespace,
    model: TabRModel,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    y: np.ndarray,
    device: torch.device,
) -> None:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    rng = np.random.default_rng(args.seed)
    candidate_queue = CandidateQueue(len(y), rng)
    y_tensor = torch.from_numpy(y.astype(np.int64))
    extra_size = max(args.candidate_size - args.batch_size, 0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = rng.permutation(len(y))
        total_loss = 0.0
        seen = 0
        started = time.time()
        for step, start in enumerate(range(0, len(y), args.batch_size), 1):
            query_idx_np = permutation[start : start + args.batch_size]
            extra_idx_np = candidate_queue.take(extra_size)
            candidate_idx_np = np.concatenate([query_idx_np, extra_idx_np])
            q_num, q_cat, q_idx = to_device_batch(
                x_num, x_cat, query_idx_np, device
            )
            c_num, c_cat, c_idx = to_device_batch(
                x_num, x_cat, candidate_idx_np, device
            )
            c_y = y_tensor[candidate_idx_np].to(device, non_blocking=True)
            q_y = y_tensor[query_idx_np].float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model.forward_train(
                    q_num,
                    q_cat,
                    q_idx,
                    c_num,
                    c_cat,
                    c_y,
                    c_idx,
                    args.context_size,
                )
                loss = F.binary_cross_entropy_with_logits(logits.float(), q_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            batch_n = len(query_idx_np)
            total_loss += float(loss) * batch_n
            seen += batch_n
            if step % 50 == 0 or seen == len(y):
                elapsed = time.time() - started
                print(
                    f"epoch={epoch}/{args.epochs} step={step} "
                    f"rows={seen:,}/{len(y):,} loss={total_loss / seen:.6f} "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )


def build_index(
    args: argparse.Namespace,
    model: TabRModel,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    device: torch.device,
    output_path: Path,
) -> None:
    if args.d_main % args.index_pq_m:
        raise ValueError("d_main must be divisible by index_pq_m")
    rng = np.random.default_rng(args.seed + 1)
    sample_size = min(args.index_train_size, len(x_num))
    sample_idx = rng.choice(len(x_num), sample_size, replace=False)
    print(f"Encoding {sample_size:,} keys to train FAISS IVF-PQ...", flush=True)
    training_keys = encode_indices(model, x_num, x_cat, sample_idx, device)

    quantizer = faiss.IndexFlatL2(args.d_main)
    index = faiss.IndexIVFPQ(
        quantizer,
        args.d_main,
        args.index_nlist,
        args.index_pq_m,
        8,
        faiss.METRIC_L2,
    )
    faiss.omp_set_num_threads(max(1, min(16, (shutil.os.cpu_count() or 1))))
    index.train(np.ascontiguousarray(training_keys, dtype=np.float32))
    del training_keys

    print("Encoding and adding all training keys to FAISS...", flush=True)
    chunk_size = 32_768
    all_indices = np.arange(len(x_num), dtype=np.int64)
    for start in range(0, len(x_num), chunk_size):
        idx = all_indices[start : start + chunk_size]
        keys = encode_indices(model, x_num, x_cat, idx, device, batch_size=16_384)
        index.add(np.ascontiguousarray(keys, dtype=np.float32))
        if start % (chunk_size * 10) == 0:
            print(f"indexed={min(start + chunk_size, len(x_num)):,}/{len(x_num):,}", flush=True)
    index.make_direct_map()
    index.nprobe = args.index_nprobe
    faiss.write_index(index, str(output_path))
    print(f"Saved FAISS index: {output_path} ({index.ntotal:,} vectors)", flush=True)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(0), flush=True)

    test_header = pd.read_csv(args.data_dir / "test.csv", nrows=0).columns.tolist()
    features = [c for c in test_header if c != "row_id"]
    train = pd.read_csv(
        args.data_dir / "train.csv", usecols=features + ["control_success"]
    )
    y = train.pop("control_success").to_numpy(dtype=np.uint8)
    print(f"train={len(train):,} features={len(features)} target_mean={y.mean():.6f}")
    x_num, x_cat, preprocessing = fit_preprocessor(train, features)
    del train

    model_config = {
        "n_num_features": int(x_num.shape[1]),
        "cat_cardinalities": [
            len(preprocessing["categorical_vocabularies"][c]) + 1
            for c in preprocessing["categorical_columns"]
        ],
        "d_main": args.d_main,
        "d_multiplier": 2.0,
        "encoder_n_blocks": 0,
        "predictor_n_blocks": 1,
        "context_dropout": args.context_dropout,
        "dropout0": args.dropout,
        "dropout1": 0.0,
    }
    model = TabRModel(**model_config).to(device)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}")
    train_model(args, model, x_num, x_cat, y, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "tabr_state.pt")
    np.save(args.output_dir / "candidate_labels.npy", y)
    metadata = {
        "model_config": model_config,
        "preprocessing": preprocessing,
        "context_size": args.context_size,
        "index_nprobe": args.index_nprobe,
        "training_rows": len(y),
        "training_target_mean": float(y.mean()),
        "source": "Official TabR architecture adapted from yandex-research/tabular-dl-tabr",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )
    # Windows PyTorch and FAISS wheels load incompatible OpenMP runtimes.
    # Run key export and FAISS construction in isolated processes.
    del model, x_num, x_cat
    if device.type == "cuda":
        torch.cuda.empty_cache()
    subprocess.run(
        [sys.executable, str(ROOT / "train2" / "export_tabr_candidate_keys.py")],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "train2" / "build_tabr_faiss_index.py")],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "train2" / "package_tabr_model.py"),
            "--remove-sources",
        ],
        check=True,
    )
    print("Training and export complete.", flush=True)


if __name__ == "__main__":
    main()

