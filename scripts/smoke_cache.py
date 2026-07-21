"""Verify the dataset cache: cached vs uncached must be bit-identical, and
cached access must be much faster. Run from repo root, PYTHONPATH=repo root.
"""
from __future__ import annotations

import time

import torch

from datasets.point_cloud_dataset import PointCloudDataset

LEN = 128


def main():
    ds_raw = PointCloudDataset("data/", length=LEN, seed=42, cache=False)

    t = time.time()
    ds_cached = PointCloudDataset("data/", length=LEN, seed=42, cache=True)
    build = time.time() - t
    print(f"cache build for {LEN} samples: {build:.1f}s  ({build/LEN*1000:.1f} ms/sample)")

    # 1. bit-identical check
    mismatch = -1
    for i in range(LEN):
        a_ed, a_es = ds_raw[i]
        b_ed, b_es = ds_cached[i]
        if not (torch.equal(a_ed, b_ed) and torch.equal(a_es, b_es)):
            mismatch = i
            break
    print(f"identical (all {LEN} samples): {mismatch == -1}"
          + ("" if mismatch == -1 else f"  MISMATCH at {mismatch}"))

    # 2. timing: simulate epochs of access
    N = 1000
    t = time.time()
    for k in range(N):
        ds_raw[k % LEN]
    raw_t = time.time() - t

    t = time.time()
    for k in range(N):
        ds_cached[k % LEN]
    cached_t = time.time() - t

    print(f"{N} accesses  uncached: {raw_t:.2f}s   cached: {cached_t:.3f}s   "
          f"speedup: {raw_t/max(cached_t,1e-6):.0f}x")

    # 3. memory footprint of the cache
    nbytes = sum(ed.numel() * ed.element_size() + es.numel() * es.element_size()
                 for ed, es in ds_cached._cache)
    print(f"cache RAM for {LEN} samples: {nbytes/1e6:.1f} MB  "
          f"-> ~{nbytes/LEN*4096/1e9:.2f} GB for the full 4096")


if __name__ == "__main__":
    main()
