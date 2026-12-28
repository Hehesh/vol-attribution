"""Summaries for the oracle calibration (PREREG.md, 'Oracle calibration')."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def load(dirpath):
    frames = [pd.read_csv(p) for p in sorted(Path(dirpath).glob("rep_*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    main = d[d.xo_row.isna()].drop(columns=[c for c in d.columns if c.startswith("xo_")])
    xo = d[d.xo_row.notna()].dropna(axis=1, how="all")
    xo_real = xo[xo.xo_real.notna()][["seed", "origin", "gap", "method", "xo_real", "xo_real_rel0", "xo_real_rel1"]]
    xo_orc = xo[xo.xo_orc.notna()][["seed", "origin", "gap", "method", "xo_orc", "xo_orc_rel0", "xo_orc_rel1"]]
    xo = xo_real.merge(xo_orc, on=["seed", "origin", "gap", "method"])
    return main, xo


def disatt(obs, r0, r1):
    return np.mean(obs) / np.sqrt(np.mean(r0) * np.mean(r1))


def boot_reps(df, fn, draws=2000, seed=0):
    """Ordinary bootstrap over independent replications (seed)."""
    seeds = df.seed.unique()
    groups = {s: g for s, g in df.groupby("seed")}
    rng = np.random.default_rng(seed)
    est = fn(df)
    vals = np.array([fn(pd.concat([groups[s] for s in rng.choice(seeds, len(seeds))])) for _ in range(draws)])
    return est, *np.nanpercentile(vals, [2.5, 97.5])


def verdict(orc_lo, orc_hi, diff_hi):
    if orc_lo > 0.8 and diff_hi < 0:
        return "evaluation-noise limited"
    if orc_hi < 0.6:
        return "intrinsic instability"
    return "inconclusive"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", type=Path, default=REPO_ROOT / "outputs/oracle")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/oracle_analysis")
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args()
    main_df, xo = load(args.dir / args.model.lower())
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (gap, method), g in main_df.groupby(["gap", "method"]):
        base = {"model": args.model, "gap": gap, "method": method, "reps": g.seed.nunique()}
        real = lambda d: disatt(d.x12_real, d.r0_real, d.r1_real)
        orc = lambda d: disatt(d.x12_orc, d.r0_orc, d.r1_orc)
        diff = lambda d: real(d) - orc(d)
        r, rl, rh = boot_reps(g, real, args.draws)
        o, ol, oh = boot_reps(g, orc, args.draws)
        d, dl, dh = boot_reps(g, diff, args.draws)
        rows.append({**base, "comparison": "1 single window: disattenuated rho(window1,window2), realized", "est": r, "lo": rl, "hi": rh})
        rows.append({**base, "comparison": "1 oracle: disattenuated rho(window1,window2)", "est": o, "lo": ol, "hi": oh})
        rows.append({**base, "comparison": "1 realized minus oracle", "est": d, "lo": dl, "hi": dh,
                     "verdict": verdict(ol, oh, dh) if gap == 0 else ""})
        for col, label in (("x12_cont_mean", "2 continuations: mean rho(window1,window2) over 20 draws"),
                           ("x12_cont_sd", "2 continuations: s.d. of that rho across draws"),
                           ("eval_rel", "2 continuations: pairwise evaluation reliability"),
                           ("eval_acc", "2 continuations: rank corr with oracle values"),
                           ("acc_real_vs_oracle", "1 realized window: rank corr with oracle values"),
                           ("mc_rel_real", "3 repeated estimation: split-half reliability, realized"),
                           ("mc_rel_orc", "3 repeated estimation: split-half reliability, oracle")):
            e, lo, hi = boot_reps(g, lambda d, c=col: d[c].mean(), args.draws)
            rows.append({**base, "comparison": label, "est": e, "lo": lo, "hi": hi})
    xrows = []
    for (gap, method), g in xo.groupby(["gap", "method"]):
        base = {"model": args.model, "gap": gap, "method": method, "reps": g.seed.nunique()}
        for tag in ("real", "orc"):
            f = lambda d, t=tag: disatt(d[f"xo_{t}"], d[f"xo_{t}_rel0"], d[f"xo_{t}_rel1"])
            e, lo, hi = boot_reps(g, f, args.draws)
            xrows.append({**base, "comparison": f"4 consecutive origins: disattenuated rho, {'realized' if tag == 'real' else 'oracle'}",
                          "est": e, "lo": lo, "hi": hi})
    rows += xrows
    # Break detection is NOT computed here: the match_* columns in the raw oracle files used ordinal (tie-broken)
    # ranks and are superseded. Use scripts/analyse_section11.py audit -> outputs/section11_analysis/audit_power.csv.
    res = pd.DataFrame(rows)
    res.to_csv(args.out / f"{args.model.lower()}_comparisons.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
