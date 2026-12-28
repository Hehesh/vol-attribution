"""Compact copies of the block files holding only what the P4b/P4c contrasts read.

The raw files are several gigabytes. Each slim file keeps the value-window Shapley estimate of each half (the
permutation mean, stored as a one-permutation array so that `shapley` returns it unchanged), value-window LOO,
block states and identities, and the run metadata.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def slim(path, destination):
    with np.load(path, allow_pickle=False) as o:
        out = {k: o[k] for k in ("meta", "K", "block_id", "block_mean_log_rv", "position")}
        out["loo"] = o["loo"][:, :1]
        for half in ("A", "B"):
            out[f"perm_marg_{half}"] = o[f"perm_marg_{half}"][:, :, :1].mean(axis=0, keepdims=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", type=Path, default=ROOT / "outputs/weekly/blocks")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/weekly/blocks_slim")
    args = ap.parse_args()
    files = sorted(args.blocks.glob("*/origin_*.npz"))
    for path in files:
        slim(path, args.out / path.parent.name / path.name)
    print(f"wrote {len(files)} slim files to {args.out}")


if __name__ == "__main__":
    main()
