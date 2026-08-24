"""Package existing TabR artifacts into model.pkl without training."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import faiss
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SUBMIT_DIR = ROOT / "submit2" / "submit"
MODEL_DIR = SUBMIT_DIR / "model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--remove-sources", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    labels = np.load(MODEL_DIR / "candidate_labels.npy")
    index = faiss.read_index(str(MODEL_DIR / "candidate_index.faiss"))
    bundle = {
        "format": "tabr_bundle_v1",
        "metadata": metadata,
        "state_bytes": (MODEL_DIR / "tabr_state.pt").read_bytes(),
        "candidate_labels": np.asarray(labels, dtype=np.float32),
        "candidate_index": faiss.serialize_index(index),
    }

    output_path = SUBMIT_DIR / "model.pkl"
    temporary_path = SUBMIT_DIR / "model.pkl.tmp"
    with temporary_path.open("wb") as file:
        pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(output_path)

    with output_path.open("rb") as file:
        check = pickle.load(file)
    if check.get("format") != "tabr_bundle_v1":
        raise RuntimeError("model.pkl validation failed")
    if len(check["candidate_labels"]) != int(metadata["training_rows"]):
        raise RuntimeError("candidate label count does not match metadata")

    if args.remove_sources:
        shutil.rmtree(MODEL_DIR)
    print(f"Saved: {output_path} ({output_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()