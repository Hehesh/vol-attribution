"""Aggregate raw experiment files into the primary-hypothesis statistics (PREREG.md A2, A7).

python scripts/analyse_exp.py --tag har --model HAR [--tag-dir outputs/exp]
Writes outputs/exp_analysis/<tag>/*.csv and prints the primary estimates.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.exp_analysis import analyse_dir
from src.stats import default_block_length, stationary_bootstrap_indices


def boot(series, stat=np.mean, mult=1.0, draws=4000, seed=0):
    """Stationary-bootstrap estimate, 95% CI and two-sided p-value for a time-ordered per-origin series."""
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(len(x), max(2.0, default_block_length(len(x)) * mult), rng, draws)
    s = np.array([stat(x[i]) for i in idx])
    p = 2 * min((s <= 0).mean(), (s >= 0).mean())
    return float(stat(x)), *np.percentile(s, [2.5, 97.5]), float(min(1.0, max(p, 1.0 / draws)))


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def h1(rel, model):
    r = rel[(rel.window == 0)]
    P = r.budget_perms.max()
    a = r[(r.method == "Shapley") & (r.budget_perms == P)].set_index("index").reliability
    b = r[(r.method == "Banzhaf") & (r.budget_perms == P)].set_index("index").reliability
    d = (a - b).dropna().sort_index()
    return {"hyp": "H1", "model": model, "contrast": "Shapley - Banzhaf reliability", **dict(zip(("est", "lo", "hi", "p"), boot(d)))}


def h2(fid, model):
    out = []
    f0 = fid[(fid.window == 0) & (fid.values_window == 0)]
    for kind in ("rand", "contig"):
        k = f0[f0.kind == kind]
        wide = k.pivot_table(index=["index", "f"], columns="method", values="rho")
        wide["diff"] = wide["SizeMatched"] - wide[["Shapley", "LOO"]].max(axis=1)
        d = wide["diff"].groupby("index").mean().sort_index()
        out.append({"hyp": "H2", "model": model, "contrast": f"size-matched - best(Shapley, LOO), {kind}",
                    **dict(zip(("est", "lo", "hi", "p"), boot(d)))})
    return out


def h3(win, model):
    out = []
    for m in ("Shapley", "LOO"):
        w = win[(win.method == m) & (win.w1 == 1)].sort_values("index")
        def ratio(ix):
            return np.nanmean(w.rho_obs.to_numpy()[ix]) / np.sqrt(np.nanmean(w.r0.to_numpy()[ix]) * np.nanmean(w.r1.to_numpy()[ix]))
        n = len(w)
        rng = np.random.default_rng(0)
        idx = stationary_bootstrap_indices(n, default_block_length(n), rng, 4000)
        s = np.array([ratio(i) for i in idx])
        est, lo, hi = ratio(np.arange(n)), *np.percentile(s, [2.5, 97.5])
        # Rule from PREREG A2, kept for the record. The "genuine change" reading is WITHDRAWN: the oracle calibration
        # shows the same low value arises when expected attribution is stable (see outputs/RESULTS_MANIFEST.md).
        verdict = "noise-limited" if lo > 0.8 else ("below-0.6" if hi < 0.6 else "inconclusive")
        out.append({"hyp": "H3", "model": model, "contrast": f"{m} disattenuated rank corr, window 1 vs 2",
                    "est": float(est), "lo": float(lo), "hi": float(hi), "p": np.nan, "prereg_rule_outcome": verdict,
                    "status": "interpretation withdrawn; see oracle calibration"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", type=Path, default=REPO_ROOT / "outputs/exp")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/exp_analysis")
    args = ap.parse_args()
    tables = analyse_dir(args.dir / args.tag, args.model)
    dest = args.out / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        v.to_csv(dest / f"{k}.csv", index=False)
    rows = [h1(tables["reliability"], args.model), *h2(tables["fidelity"], args.model), *h3(tables["windows"], args.model)]
    summary = pd.DataFrame(rows)
    summary.to_csv(dest / "primary.csv", index=False)
    print(f"{args.tag}: {tables['fidelity']['index'].nunique()} origins")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
