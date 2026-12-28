"""Holm-adjusted table for the ten pre-registered primary tests (PREREG.md A7): H1 (2), H2 (4), H4 (4)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "outputs/exp_analysis"


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="Directory with the analysed har and xgb subdirectories.")
    ROOT = ap.parse_args().root
    rows = []
    for tag in ("har", "xgb"):
        p = pd.read_csv(ROOT / tag / "primary.csv")
        rows += p[p.hyp.isin(["H1", "H2"])].to_dict("records")
        for r in pd.read_csv(ROOT / tag / "h4.csv").to_dict("records"):
            rows.append({"hyp": "H4", "model": r["model"], "contrast": f"beta similarity, {r['method']}", "est": r["beta"],
                         "lo": r["beta_lo"], "hi": r["beta_hi"], "p": r["p"]})
    d = pd.DataFrame(rows)[["hyp", "model", "contrast", "est", "lo", "hi", "p"]]
    order, run, adj = np.argsort(d.p.values), 0.0, np.empty(len(d))
    for k, i in enumerate(order):
        run = max(run, (len(d) - k) * d.p.values[i])
        adj[i] = min(1.0, run)
    d["p_holm"] = adj
    d.to_csv(ROOT / "primary_holm.csv", index=False)
    print(d.round(4).to_string())


if __name__ == "__main__":
    main()
