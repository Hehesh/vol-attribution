"""H4: regime-conditioned attribution panel (PREREG.md A8).

python scripts/analyse_h4.py --tag har --model HAR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.exp_analysis import load, shapley
from src.forecasting import DEFAULT_DATASET_PATH, load_forecasting_data
from src.stats import default_block_length, stationary_bootstrap_indices


def state(log_rv, ret):
    x = log_rv[np.isfinite(log_rv)]
    r = ret[np.isfinite(ret)]
    ac = np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 3 else np.nan
    return np.array([x.mean(), ac, skew(r) if len(r) > 3 else np.nan])


def build_panel(directory, data):
    log_rv, ret = data["log_rv_1"].to_numpy(), data["daily_return"].to_numpy()
    rows = []
    for path in sorted(Path(directory).glob("origin_*.npz")):
        o = load(path)
        info = json.loads(str(o.pop("meta")))
        p, ids, K = int(o["position"]), o["block_id"], int(o["K"])
        z = state(log_rv[p - 22:p], ret[p - 22:p])
        # Runs made before positions were stored used the daily 22-session grid.
        starts = o["block_start"] if "block_start" in o else ids * 22
        ends = o["block_end"] if "block_end" in o else ids * 22 + 21
        X = np.array([state(log_rv[a:e + 1], ret[a:e + 1]) for a, e in zip(starts, ends)])
        sd = np.nanstd(X, axis=0)
        sim = -np.sqrt(np.nansum(((X - z) / sd) ** 2, axis=1))
        vals = {"LOO": o["loo"][:, 0], "Shapley": np.vstack([o["perm_marg_A"][:, :, 0], o["perm_marg_B"][:, :, 0]]).mean(0)}
        for m, v in vals.items():
            sc = v.std()
            rows += [{"method": m, "origin": info["index"], "block": int(b), "y": float(vi / sc), "sim": float(si)}
                     for b, vi, si in zip(ids, v, sim)]
    return pd.DataFrame(rows)


def demean2(y, g1, g2, iters=50):
    """Two-way within transformation (alternating projections) for an unbalanced panel."""
    y = y.copy()
    for _ in range(iters):
        y -= pd.Series(y).groupby(g1).transform("mean").to_numpy()
        y -= pd.Series(y).groupby(g2).transform("mean").to_numpy()
    return y


def beta_fe(df):
    ok = np.isfinite(df.y) & np.isfinite(df.sim)
    df = df[ok]
    b, o = df.block.to_numpy(), df.origin.to_numpy()
    yd, sd_ = demean2(df.y.to_numpy(), b, o), demean2(df.sim.to_numpy(), b, o)
    return float((sd_ @ yd) / (sd_ @ sd_))


def oos_gain(df, cut):
    """Gain in within-origin R2 from adding similarity to block effects, test origins only."""
    train, test = df[df.origin < cut], df[df.origin >= cut]
    ok = lambda d: d[np.isfinite(d.y) & np.isfinite(d.sim)]
    train, test = ok(train), ok(test)
    b = beta_fe(train)
    alpha = (train.y - b * train.sim).groupby(train.block).mean()
    test = test[test.block.isin(alpha.index)].copy()
    test["a"] = test.block.map(alpha)
    for name, pred in (("p0", test.a), ("p1", test.a + b * test.sim)):
        test[name] = pred - pred.groupby(test.origin).transform("mean")
    yt = test.y - test.y.groupby(test.origin).transform("mean")
    per_origin = []
    for o, g in test.groupby("origin"):
        yy = yt.loc[g.index]
        per_origin.append((float(((yy - g.p0) ** 2).sum()), float(((yy - g.p1) ** 2).sum()), float((yy ** 2).sum())))
    s = np.array(per_origin)
    return s


def gain_stat(s):
    return 1 - s[:, 1].sum() / s[:, 2].sum() - (1 - s[:, 0].sum() / s[:, 2].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", type=Path, default=REPO_ROOT / "outputs/exp")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/exp_analysis")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Daily dataset the run was made on.")
    args = ap.parse_args()
    panel = build_panel(args.dir / args.tag, load_forecasting_data(args.data))
    dest = args.out / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, df in panel.groupby("method"):
        origins = np.sort(df.origin.unique())
        n = len(origins)
        cut = origins[int(0.6 * n)]
        est = beta_fe(df)
        rng = np.random.default_rng(0)
        idx = stationary_bootstrap_indices(n, default_block_length(n), rng, args.draws)
        by_origin = {o: g for o, g in df.groupby("origin")}
        boot = []
        for ix in idx:
            parts = [by_origin[origins[j]].assign(origin=k) for k, j in enumerate(ix)]
            boot.append(beta_fe(pd.concat(parts)))
        boot = np.array(boot)
        p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
        s = oos_gain(df, cut)
        te = np.arange(len(s))
        ib = stationary_bootstrap_indices(len(s), default_block_length(len(s)), np.random.default_rng(1), args.draws)
        g_boot = np.array([gain_stat(s[i]) for i in ib])
        rows.append({"hyp": "H4", "model": args.model, "method": m, "beta": est, "beta_lo": np.percentile(boot, 2.5),
                     "beta_hi": np.percentile(boot, 97.5), "p": max(p, 1.0 / args.draws), "oos_gain": gain_stat(s),
                     "oos_lo": np.percentile(g_boot, 2.5), "oos_hi": np.percentile(g_boot, 97.5),
                     "origins": n, "test_origins": len(s)})
    out = pd.DataFrame(rows)
    out.to_csv(dest / "h4.csv", index=False)
    panel.to_csv(dest / "h4_panel.csv.gz", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
