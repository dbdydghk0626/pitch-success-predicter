"""Evaluation-server inference entry point for submit2 TabR."""

from __future__ import annotations

import os
if os.name == "nt":
    # Windows PyTorch and faiss-cpu wheels bundle different OpenMP runtimes.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import io
import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch

from tabr_model import TabRModel


ID_COL = "row_id"
TARGET_COL = "control_success"
ROOT = Path(__file__).resolve().parent


def transform(frame: pd.DataFrame, prep: dict) -> tuple[np.ndarray, np.ndarray]:
    frame = frame[prep["features"]]
    cat_arrays = []
    for col in prep["categorical_columns"]:
        vocab = prep["categorical_vocabularies"][col]
        mapping = {value: i + 1 for i, value in enumerate(vocab)}
        tokens = frame[col].astype("string").fillna("__MISSING__")
        cat_arrays.append(tokens.map(mapping).fillna(0).to_numpy(dtype=np.int32))
    x_cat = np.stack(cat_arrays, axis=1)

    x_num = (
        frame[prep["numerical_columns"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(np.float64)
    )
    medians = np.asarray(prep["numerical_medians"], dtype=np.float64)
    means = np.asarray(prep["numerical_means"], dtype=np.float64)
    stds = np.asarray(prep["numerical_stds"], dtype=np.float64)
    missing = ~np.isfinite(x_num)
    if missing.any():
        x_num[missing] = medians[np.where(missing)[1]]
    x_num = np.clip((x_num - means) / stds, -12.0, 12.0).astype(np.float32)
    return x_num, x_cat


@torch.inference_mode()
def predict(
    model: TabRModel,
    index,
    labels: np.ndarray,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    context_size: int,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    model.eval()
    predictions = []
    for start in range(0, len(x_num), batch_size):
        num = torch.from_numpy(x_num[start : start + batch_size]).to(device)
        cat = torch.from_numpy(x_cat[start : start + batch_size]).to(
            device, dtype=torch.long
        )
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            x, query_k = model.encode(num, cat)
        query_np = np.ascontiguousarray(query_k.float().cpu().numpy())
        _, neighbor_idx = index.search(query_np, context_size)
        if (neighbor_idx < 0).any():
            raise RuntimeError("FAISS returned an invalid neighbor index")

        unique_idx, inverse = np.unique(neighbor_idx.reshape(-1), return_inverse=True)
        reconstructed = index.reconstruct_batch(unique_idx.astype(np.int64))
        context_np = reconstructed[inverse].reshape(
            len(query_np), context_size, model.d_main
        )
        context_k = torch.from_numpy(context_np).to(device)
        context_y = torch.from_numpy(labels[neighbor_idx]).to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = model.predict_from_context(x, query_k, context_k, context_y)
        predictions.append(torch.sigmoid(logits.float()).cpu().numpy())
        print(f"predicted={min(start + batch_size, len(x_num)):,}/{len(x_num):,}")
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)


def main() -> None:
    data_dir = ROOT / "data"
    model_dir = ROOT / "model"
    output_dir = ROOT / "output"
    with (ROOT / "model.pkl").open("rb") as file:
        bundle = pickle.load(file)
    metadata = bundle["metadata"]
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    sample = pd.read_csv(data_dir / "sample_submission.csv", encoding="utf-8-sig")
    if ID_COL not in test or list(sample.columns) != [ID_COL, TARGET_COL]:
        raise ValueError("Unexpected test/submission schema")

    x_num, x_cat = transform(test, metadata["preprocessing"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabRModel(**metadata["model_config"]).to(device)
    state = torch.load(
        io.BytesIO(bundle["state_bytes"]), map_location=device, weights_only=True
    )
    model.load_state_dict(state)
    labels = np.asarray(bundle["candidate_labels"], dtype=np.float32)
    index = faiss.deserialize_index(
        np.ascontiguousarray(bundle["candidate_index"], dtype=np.uint8)
    )
    index.nprobe = int(metadata["index_nprobe"])
    faiss.omp_set_num_threads(max(1, min(16, os.cpu_count() or 1)))

    preds = predict(
        model,
        index,
        labels,
        x_num,
        x_cat,
        int(metadata["context_size"]),
        device,
    )
    pred_map = dict(zip(test[ID_COL], preds))
    if not sample[ID_COL].isin(pred_map).all():
        raise ValueError("sample_submission contains row_id absent from test.csv")
    sample[TARGET_COL] = sample[ID_COL].map(pred_map).astype(float)
    if not sample[TARGET_COL].between(0.0, 1.0).all():
        raise ValueError("Predictions must be finite probabilities in [0, 1]")
    output_dir.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_dir / "submission.csv", index=False, encoding="utf-8")
    print(f"Saved: {output_dir / 'submission.csv'} ({len(sample):,} rows)")


if __name__ == "__main__":
    main()

