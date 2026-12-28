"""Descriptive analysis of the marginal-contribution curves m_i(k) (PREREG.md, marginal-contribution curves)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.stats import default_block_length, stationary_bootstrap_indices

ROOT = REPO_ROOT / "outputs/exp_analysis"


def shape_class(m, se):
    pos, neg = (m > 2 * se).any(), (m < -2 * se).any()
    if pos and neg:
        return "sign-changing"
    return "flat" if (m.max() - m.min()) < 2 * se.mean() else "smooth"


def curvature(m):
    loo, shap = m[-1], m.mean()
    d = abs(loo) + abs(shap)
    return abs(loo - shap) / d if d > 0 else np.nan


def boot_mean(series_by_origin, draws=2000):
    x = np.asarray(series_by_origin, float)
    x = x[np.isfinite(x)]
    idx = stationary_bootstrap_indices(len(x), default_block_length(len(x)), np.random.default_rng(0), draws)
    b = x[idx].mean(axis=1)
    return float(x.mean()), *np.percentile(b, [2.5, 97.5])


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="Directory with one analysed subdirectory per model tag.")
    ap.add_argument("--tags", nargs="+", default=["har:HAR", "xgb:XGBoost"], help="subdirectory:model pairs")
    args = ap.parse_args()
    ROOT = args.root
    rows, curves = [], []
    for tag, model in (t.split(":", 1) for t in args.tags):
        d = pd.read_csv(ROOT / tag / "curves.csv")
        for (index, block), g in d.groupby(["index", "block"]):
            g = g.sort_values("size")
            pos = g[g["size"] > 0]
            m, se = pos.m.to_numpy(), pos.se.to_numpy()
            norm = np.abs(g.m).max()
            curves.append({"model": model, "index": index, "block": block, "class": g["class"].iloc[0],
                           "shape": shape_class(m, se), "R": curvature(m), "m0_exact_zero": bool(g.m.iloc[0] == 0.0),
                           "sizes": g.size_frac.to_numpy(), "m_norm": (g.m / norm).to_numpy() if norm > 0 else g.m.to_numpy()})
    c = pd.DataFrame(curves)
    out = []
    for (model, cls), g in list(c.groupby(["model", "class"])) + [((m, "all"), x) for m, x in c.groupby("model")]:
        by_origin = g.groupby("index").R.mean()
        est, lo, hi = boot_mean(by_origin.sort_index().to_numpy())
        out.append({"model": model, "block_class": cls, "curves": len(g), "origins": g["index"].nunique(),
                    "share_flat": (g["shape"] == "flat").mean(), "share_smooth": (g["shape"] == "smooth").mean(),
                    "share_sign_changing": (g["shape"] == "sign-changing").mean(), "curvature_R": est, "R_lo": lo, "R_hi": hi,
                    "share_m0_exact_zero": g.m0_exact_zero.mean()})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "curves_summary.csv", index=False)
    # mean normalised curve by size bin, for the figure
    bins = np.linspace(0, 1, 9)
    prof = []
    for (model, cls), g in c.groupby(["model", "class"]):
        for lo, hi in zip(bins[:-1], bins[1:]):
            vals = [mm[(s >= lo) & (s < hi + (1e-9 if hi == 1 else 0))].mean() for s, mm in zip(g.sizes, g.m_norm)
                    if ((s >= lo) & (s < hi)).any()]
            prof.append({"model": model, "block_class": cls, "size_mid": (lo + hi) / 2, "mean_norm_m": float(np.mean(vals)) if vals else np.nan,
                         "n": len(vals)})
    pd.DataFrame(prof).to_csv(ROOT / "curves_profile.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
