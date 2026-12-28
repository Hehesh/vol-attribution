"""Summaries for the advice-section-11 audit and tests (PREREG.md)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
pd.set_option("display.width", 250, "display.max_columns", 30)


def read_all(directory, pattern):
    return pd.concat([pd.read_csv(p) for p in sorted(Path(directory).glob(pattern))], ignore_index=True)


def boot_mean(x, draws=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(len(x), size=len(x))].mean() for _ in range(draws)])
    return float(x.mean()), *np.percentile(m, [2.5, 97.5])


# ------------------------------------------------------------------ audit
VARIANTS = ["real_ordinal", "real_avgties", "orc300_ordinal", "orc300_avgties", "orc300_pearson",
            "avg20_avgties", "cont20_mean_corr_ordinal", "cont20_mean_corr_avgties"]


def power_ci(null, alt, draws=2000, seed=0):
    rng = np.random.default_rng(seed)
    thr = np.percentile(null, 95)
    pw = np.array([(alt[rng.integers(len(alt), size=len(alt))] > np.percentile(null[rng.integers(len(null), size=len(null))], 95)).mean()
                   for _ in range(draws)])
    return float((alt > thr).mean()), float(thr), *np.percentile(pw, [2.5, 97.5])


def audit(args):
    d = read_all(args.root / "audit", "rep_*.csv")
    per = d.groupby(["gap", "method", "seed"])[VARIANTS].mean().reset_index()
    # 1. does the audit reproduce the first run's numbers (same machine)?
    old = read_all(args.root / "oracle/har", "rep_*.csv")
    old = old[old.xo_row.isna()][["seed", "origin", "gap", "method", "match_real", "match_orc", "match_cont"]]
    m = d.merge(old, on=["seed", "origin", "gap", "method"])
    print("Reproduction of the original run (max abs difference, same cluster):")
    for a, b in (("real_ordinal", "match_real"), ("orc300_ordinal", "match_orc"), ("cont20_mean_corr_ordinal", "match_cont")):
        print(f"  {a:28s} vs {b:11s} {np.nanmax(np.abs(m[a] - m[b])):.2e}  (n={m[a].notna().sum()})")
    rows = []
    for method in ("Shapley", "LOO"):
        for v in VARIANTS:
            null = per[(per.gap == 0) & (per.method == method)][v].to_numpy()
            row = {"method": method, "variant": v, "null_sd": null.std(ddof=1), "threshold": np.percentile(null, 95)}
            for gap in (0.5, 1.0):
                alt = per[(per.gap == gap) & (per.method == method)][v].to_numpy()
                p, thr, lo, hi = power_ci(null, alt)
                row.update({f"mean_g{gap}": alt.mean(), f"power_g{gap}": p, f"lo_g{gap}": lo, f"hi_g{gap}": hi})
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "audit_power.csv", index=False)
    print(res.round(3).to_string(index=False))


# ------------------------------------------------------------------ test 1
def lengths(args):
    d = read_all(args.root / "section11/lengths", "rep_*.csv")
    cols = ["spearman_real_vs_orc", "pearson_real_vs_orc", "spearman_orc_vs_orc22", "spearman_cont_vs_orc", "eval_rel", "rel_real", "rel_orc"]
    per = d.groupby(["method", "length", "seed"])[cols].mean().reset_index()
    rows = []
    for (method, length), g in per.groupby(["method", "length"]):
        row = {"method": method, "length": length, "reps": len(g)}
        for c in cols:
            e, lo, hi = boot_mean(g[c])
            row.update({c: e, c + "_lo": lo, c + "_hi": hi})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "lengths.csv", index=False)
    show = res[["method", "length", "spearman_real_vs_orc", "spearman_real_vs_orc_lo", "spearman_real_vs_orc_hi",
                "pearson_real_vs_orc", "spearman_cont_vs_orc", "eval_rel", "spearman_orc_vs_orc22", "rel_real", "reps"]]
    print(show.round(3).to_string(index=False))
    for method in ("Shapley", "LOO"):
        w = per[per.method == method].pivot(index="seed", columns="length", values="spearman_real_vs_orc")
        for a, b in ((66, 5), (66, 22), (22, 5)):
            e, lo, hi = boot_mean(w[a] - w[b])
            print(f"{method}: rank corr with oracle, L={a} minus L={b}: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")


# ------------------------------------------------------------------ test 2
def vardecomp(args):
    out = []
    for gap in ("0.0", "1.0"):
        P = read_all(args.root / "section11/vardecomp", f"players_gap{gap}_rep*.csv")
        S = read_all(args.root / "section11/vardecomp", f"summary_gap{gap}_rep*.csv")
        for method in ("Shapley", "Banzhaf", "LOO"):
            p, s = P[P.method == method], S[S.method == method]
            row = {"gap": float(gap), "method": method, "histories": s.seed.nunique(),
                   "ratio_exact": float(np.median(p.var_pred_exact / p.var_emp)),
                   "ratio_onefactor": float(np.median(p.var_pred_onefactor / p.var_emp)),
                   "ratio_diag": float(np.median(p.var_pred_diag / p.var_emp)),
                   "corr_log_exact": float(np.corrcoef(np.log(p.var_pred_exact), np.log(p.var_emp))[0, 1]),
                   "cross_cov_share": float(np.median(1 - p.var_pred_diag / p.var_pred_exact)),
                   "n_eff": float(p.n_eff.median()), "rho_bar": float(p.rho_bar.median()),
                   "snr": float(s.snr.median()), "pred_reliability": float(s.pred_reliability.mean()),
                   "emp_pearson": float(s.emp_pearson.mean()), "emp_spearman": float(s.emp_spearman.mean()),
                   "noise_var": float(s.noise_var.median())}
            out.append(row)
    res = pd.DataFrame(out)
    res["agrees_exact_0.8_1.25"] = res.ratio_exact.between(0.8, 1.25)
    res["agrees_onefactor_0.8_1.25"] = res.ratio_onefactor.between(0.8, 1.25)
    res.to_csv(args.out / "vardecomp.csv", index=False)
    print(res.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("audit", "lengths", "vardecomp"))
    ap.add_argument("--root", type=Path, default=REPO_ROOT / "outputs")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/section11_analysis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"audit": audit, "lengths": lengths, "vardecomp": vardecomp}[args.part](args)


if __name__ == "__main__":
    main()
