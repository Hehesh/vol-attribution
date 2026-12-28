"""Summarise Layer C: paired Shapley-vs-LOO comparisons with stationary block-bootstrap intervals.

Origin-level metrics are time-ordered and serially dependent, so intervals use the
stationary bootstrap (src/stats.py), not an i.i.d. bootstrap. The bootstrap mean block
length defaults to n^(1/3); shorter and longer values are reported as a sensitivity check.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.stats import block_bootstrap_ci, default_block_length

METRICS = ("lds_10", "lds_25", "lds_50", "lds_75", "removal_auc")
IN_WINDOW = ("lds_in_10", "lds_in_25", "lds_in_50", "lds_in_75")
BASELINES = ("Banzhaf", "Recency", "StateSimilarity", "Random", "CooksD")


def wide(metrics, method, column):
    sub = metrics[metrics.method == method].sort_values("origin_target_date")
    return sub.set_index("origin_target_date")[column]


def paired_table(metrics, ci_seed=0):
    rows = []
    for metric in [m for m in METRICS + IN_WINDOW if m in metrics.columns]:
        diff = (wide(metrics, "Shapley", metric) - wide(metrics, "LOO", metric)).dropna()
        n = len(diff)
        mean, lo, hi = block_bootstrap_ci(diff.to_numpy(), np.mean, seed=ci_seed)
        # block-length sensitivity (half and double the rule of thumb)
        sens = [block_bootstrap_ci(diff.to_numpy(), np.mean, mean_block=b, seed=ci_seed)[1:]
                for b in (max(2, default_block_length(n) / 2), default_block_length(n) * 2)]
        better = (diff < 0) if metric == "removal_auc" else (diff > 0)
        rows.append({"metric": metric, "origins": n, "mean_shap_minus_loo": mean, "ci_lo": lo, "ci_hi": hi,
                     "ci_lo_short_block": sens[0][0], "ci_hi_short_block": sens[0][1],
                     "ci_lo_long_block": sens[1][0], "ci_hi_long_block": sens[1][1],
                     "shap_better_rate": float(better.mean())})
    return pd.DataFrame(rows)


def method_table(metrics):
    cols = [m for m in METRICS + IN_WINDOW if m in metrics.columns]
    return (metrics.groupby("method")[cols].mean()
            .reindex(["LOO", "Shapley", *BASELINES]).dropna(how="all"))


def class_recovery(metrics):
    """Slope of predicted on true stress-removal effects, through the origin, across origins.

    slope = sum(pred * true) / sum(true^2): 1 means the summed stress values track the true effect
    one-for-one, 0 means no relation. Weighting by true^2 keeps noisy near-zero effects from
    dominating (a pooled ratio is unidentified when effects of both signs net to zero).
    """
    from src.stats import stationary_bootstrap_indices
    rows = []
    for method in ("LOO", "Shapley", "Banzhaf"):
        sub = metrics[metrics.method == method].sort_values("origin_target_date")
        if sub.empty:
            continue
        pred, true = sub["stress_value_sum"].to_numpy(), sub["stress_true_effect"].to_numpy()
        slope = lambda p, t: float((p * t).sum() / (t * t).sum())
        idx = stationary_bootstrap_indices(len(sub), default_block_length(len(sub)), np.random.default_rng(0), 2000)
        boots = np.array([slope(pred[i], true[i]) for i in idx])
        rows.append({"method": method, "slope": slope(pred, true), "ci_lo": np.percentile(boots, 2.5),
                     "ci_hi": np.percentile(boots, 97.5), "origins": len(sub)})
    return pd.DataFrame(rows)


def group_table(metrics):
    g = metrics[metrics.method == "LOO"].sort_values("origin_target_date")
    diff = (g["group_mae_shapley"] - g["group_mae_loo"]).to_numpy()
    mean, lo, hi = block_bootstrap_ci(diff, np.mean)
    return pd.DataFrame([{"origins": len(g), "mae_shapley_minus_loo": mean, "ci_lo": lo, "ci_hi": hi,
                          "median_loo_gap_share": float(g["group_loo_gap_share"].median()),
                          "share_origins_complements": float((g["group_loo_gap_share"] > 0).mean()),
                          "mean_label_recall_na": np.nan}])


def stability(values):
    """Spearman rank correlation of block values between consecutive origins, on shared blocks."""
    out = {}
    for method, group in values.groupby("method"):
        wide_v = group.pivot(index="origin_target_date", columns="block_id", values="value").sort_index()
        rhos = []
        for a, b in zip(wide_v.index[:-1], wide_v.index[1:]):
            both = wide_v.loc[[a, b]].dropna(axis=1)
            if both.shape[1] > 5:
                rhos.append(spearmanr(both.iloc[0], both.iloc[1]).statistic)
        out[method] = float(np.nanmean(rhos)) if rhos else np.nan
    return pd.Series(out, name="mean_adjacent_origin_rank_corr")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "outputs/layer_c")
    args = parser.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    for tag in args.tags:
        d = args.root / tag
        metrics = pd.read_csv(d / "origin_metrics.csv", parse_dates=["origin_target_date"])
        print(f"\n================ {tag}: {metrics.origin_target_date.nunique()} origins ================")
        paired = paired_table(metrics)
        print("\nPaired Shapley - LOO (LDS: positive = Shapley better; removal_auc: negative = Shapley better)")
        print(paired.to_string(index=False))
        print("\nMean metric by method\n", method_table(metrics).to_string())
        rec = class_recovery(metrics)
        print("\nSlope of summed stress values on the true stress-removal effect\n", rec.to_string(index=False))
        print("\nRegime-group (3 terciles, exact) test\n", group_table(metrics).drop(columns="mean_label_recall_na").to_string(index=False))
        paired.to_csv(d / "summary_paired.csv", index=False)
        rec.to_csv(d / "summary_class_recovery.csv", index=False)
        group_table(metrics).drop(columns="mean_label_recall_na").to_csv(d / "summary_group.csv", index=False)
        if (d / "block_values.csv").exists():
            st = stability(pd.read_csv(d / "block_values.csv", parse_dates=["origin_target_date"]))
            print("\nRank stability across adjacent origins\n", st.to_string())
            st.to_csv(d / "summary_stability.csv")


if __name__ == "__main__":
    main()
