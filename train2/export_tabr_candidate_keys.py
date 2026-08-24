"""Export trained TabR keys without importing FAISS (avoids Windows OpenMP clash)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SUBMIT_DIR = ROOT / "submit2" / "submit"
MODEL_DIR = SUBMIT_DIR / "model"
sys.path.insert(0, str(SUBMIT_DIR))
from tabr_model import TabRModel  # noqa: E402


def transform(frame: pd.DataFrame, prep: dict) -> tuple[np.ndarray, np.ndarray]:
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
    return np.clip((x_num - means) / stds, -12.0, 12.0).astype(np.float32), x_cat


@torch.inference_mode()
def main() -> None:
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    prep = metadata["preprocessing"]
    frame = pd.read_csv(ROOT / "data" / "train.csv", usecols=prep["features"])
    x_num, x_cat = transform(frame, prep)
    del frame

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabRModel(**metadata["model_config"]).to(device)
    model.load_state_dict(
        torch.load(MODEL_DIR / "tabr_state.pt", map_location=device, weights_only=True)
    )
    model.eval()

    output_path = MODEL_DIR / "candidate_keys.npy"
    keys = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float16,
        shape=(len(x_num), model.d_main),
    )
    batch_size = 16_384
    for start in range(0, len(x_num), batch_size):
        end = min(start + batch_size, len(x_num))
        num = torch.from_numpy(x_num[start:end]).to(device)
        cat = torch.from_numpy(x_cat[start:end]).to(device, dtype=torch.long)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            key = model.encode(num, cat)[1]
        keys[start:end] = key.float().cpu().numpy().astype(np.float16)
        if start % (batch_size * 10) == 0:
            print(f"encoded={end:,}/{len(x_num):,}", flush=True)
    keys.flush()
    print(f"Saved temporary keys: {output_path}", flush=True)


if __name__ == "__main__":
    main()
