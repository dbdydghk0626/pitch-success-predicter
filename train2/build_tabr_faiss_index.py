"""Build the compressed TabR retrieval index without importing PyTorch."""

from __future__ import annotations

import json
import os
from pathlib import Path

import faiss
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "submit2" / "submit" / "model"


def main() -> None:
    metadata_path = MODEL_DIR / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    keys_path = MODEL_DIR / "candidate_keys.npy"
    keys = np.load(keys_path, mmap_mode="r")
    n, d = keys.shape
    nlist = min(2048, max(64, int(np.sqrt(n) * 2)))
    pq_m = 16
    if d % pq_m:
        raise ValueError(f"Key dimension {d} must be divisible by PQ m={pq_m}")
    nprobe = 48
    rng = np.random.default_rng(43)
    sample_idx = rng.choice(n, min(150_000, n), replace=False)
    training_keys = np.ascontiguousarray(keys[sample_idx], dtype=np.float32)

    faiss.omp_set_num_threads(max(1, min(16, os.cpu_count() or 1)))
    index = faiss.IndexIVFPQ(
        faiss.IndexFlatL2(d), d, nlist, pq_m, 8, faiss.METRIC_L2
    )
    print(f"Training IVF-PQ: n={n:,} d={d} nlist={nlist} pq_m={pq_m}", flush=True)
    index.train(training_keys)
    del training_keys

    chunk_size = 65_536
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        index.add(np.ascontiguousarray(keys[start:end], dtype=np.float32))
        if start % (chunk_size * 5) == 0:
            print(f"indexed={end:,}/{n:,}", flush=True)
    index.make_direct_map()
    index.nprobe = nprobe
    index_path = MODEL_DIR / "candidate_index.faiss"
    faiss.write_index(index, str(index_path))

    metadata["index_nprobe"] = nprobe
    metadata["index_nlist"] = nlist
    metadata["index_pq_m"] = pq_m
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    del keys
    keys_path.unlink()
    print(f"Saved: {index_path} ({index.ntotal:,} vectors)", flush=True)
    print(f"Removed temporary file: {keys_path}", flush=True)


if __name__ == "__main__":
    main()
