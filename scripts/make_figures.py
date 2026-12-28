"""Figures from saved results, written to outputs/figures/make_figures/. Light-mode print palette validated with the dataviz validator
(blue / orange / aqua pass the adjacent and all-pairs CVD and normal-vision gates; aqua is below 3:1
contrast on white, so it always carries a direct label, a dash pattern and a distinct marker)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.stats import block_bootstrap_ci  # noqa: E402

OUT = REPO_ROOT / "outputs/figures/make_figures"
B, C = REPO_ROOT / "outputs/layer_b", REPO_ROOT / "outputs/layer_c"

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SHAP, LOO, BANZ, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
STYLE = {"Shapley": dict(color=SHAP, ls="-", marker="o"), "LOO": dict(color=LOO, ls="-", marker="s"),
         "Banzhaf": dict(color=BANZ, ls=(0, (4, 2)), marker="^")}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "legend.frameon": False, "savefig.dpi": 300})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def sim_files():
    return {m: B / tag / "replications.csv" for m, tag in (("HAR", "har_v3"), ("XGBoost", "xgboost_v3"), ("GARCH", "garch_v3"))
            if (B / tag / "replications.csv").exists()}


def class_recovery_figure():
    """Share of the true stress-removal effect recovered, by number of stress episodes."""
    files = sim_files()
    rows, cols = len(files), 2
    if not rows:
        return
    fig, axes = plt.subplots(rows, cols, figsize=(6.6, 2.3 * rows), sharey=True, squeeze=False)
    empty_cells = []
    for r, (model, path) in enumerate(files.items()):
        df = pd.read_csv(path)
        df = df[(df.forward == "stress") & (df.gap > 0) & df.method.isin(STYLE)].copy()
        df["ratio"] = df["stress_value_sum"] / df["stress_true_effect"]
        for c, gap in enumerate((0.5, 1.0)):
            ax = axes[r, c]
            sub = df[df.gap == gap]
            if sub.empty:
                ax.axis("off")
                empty_cells.append(ax)
                continue
            for method, st in STYLE.items():
                m = sub[sub.method == method].groupby("episodes")["ratio"].median()
                ax.plot(m.index, m.values, lw=2, ms=6, mec=SURFACE, mew=1.2, **st, label=method)
            ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_xticks([1, 2, 4, 8])
            ax.set_xticklabels([1, 2, 4, 8])
            ax.set_title(f"{model}, stress-calm gap {gap:g}", fontsize=9, color=INK, loc="left")
            ax.tick_params(labelleft=True)      # sharey hides these; keep them on every panel
            if c == 0:
                ax.set_ylabel("share of true effect recovered")
            if r == rows - 1:
                ax.set_xlabel("number of stress episodes in history")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if empty_cells:   # use the empty cell for the legend so it never covers data
        empty_cells[0].legend(handles, labels, loc="center", fontsize=9)
    else:
        axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_class_recovery")


def lds_by_fraction_figure():
    """Paired Shapley-minus-LOO group-removal prediction by deletion size (HAR simulation)."""
    path = B / "har_v3" / "paired_summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path)
    s = s[(s.gap == 1.0) & (s.forward == "stress") & s.episodes.isin([1, 4, 8])]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
    fr = [10, 25, 50, 75]
    for ax, (k, g) in zip(axes, s.groupby("episodes")):
        g = g.iloc[0]
        y = [g[f"lds_{f}_shap_minus_loo"] for f in fr]
        lo = [g.get(f"lds_{f}_ci_lo", np.nan) for f in fr]
        hi = [g.get(f"lds_{f}_ci_hi", np.nan) for f in fr]
        ax.fill_between(fr, lo, hi, color=SHAP, alpha=0.18, lw=0)
        ax.plot(fr, y, color=SHAP, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{k} stress episode{'s' if k > 1 else ''}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("share of blocks removed (%)")
        ax.set_xticks(fr)
    axes[0].set_ylabel("Shapley minus LOO\n(rank correlation)")
    axes[0].text(0.03, 0.04, "LOO better", transform=axes[0].transAxes, fontsize=8, color=INK2)
    axes[0].text(0.03, 0.92, "Shapley better", transform=axes[0].transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_lds_by_fraction")


def spy_paired_figure():
    """SPY: paired Shapley-minus-LOO with stationary block-bootstrap intervals, by model."""
    tags = [("HAR", "har"), ("XGBoost", "xgboost"), ("XGBoost (rich)", "xgboost_rich"), ("GARCH", "garch"), ("NN", "nn")]
    panels = [("lds_25", "25% removed", "rank correlation:\nright = Shapley better"),
              ("lds_75", "75% removed", "rank correlation:\nright = Shapley better"),
              ("removal_auc", "Removal curve", "utility change:\nleft = Shapley better")]
    present = [(n, t) for n, t in tags if (C / t / "origin_metrics.csv").exists()]
    if not present:
        return
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 0.5 * len(present) + 1.6), sharey=True)
    for ax, (metric, title, xlabel) in zip(axes, panels):
        for i, (name, tag) in enumerate(present):
            m = pd.read_csv(C / tag / "origin_metrics.csv", parse_dates=["origin_target_date"])
            a = m[m.method == "Shapley"].set_index("origin_target_date")[metric].sort_index()
            b = m[m.method == "LOO"].set_index("origin_target_date")[metric].sort_index()
            point, lo, hi = block_bootstrap_ci((a - b).dropna().to_numpy(), np.mean)
            ax.plot([lo, hi], [i, i], color=SHAP, lw=2)
            ax.plot(point, i, "o", color=SHAP, ms=7, mec=SURFACE, mew=1.2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_yticks(range(len(present)))
        ax.set_yticklabels([n for n, _ in present])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_spy_paired")


def spy_ladder_figure():
    """Spearman agreement between Shapley and LOO values at each origin, by model."""
    tags = [("HAR", "har"), ("XGBoost", "xgboost"), ("XGBoost (rich)", "xgboost_rich"), ("GARCH", "garch"), ("NN", "nn")]
    data, names = [], []
    for name, tag in tags:
        p = C / tag / "block_values.csv"
        if not p.exists():
            continue
        v = pd.read_csv(p)
        v = v[v.method.isin(["LOO", "Shapley"])].pivot_table(index=["origin_target_date", "block_id"], columns="method", values="value")
        rho = v.groupby(level=0).apply(lambda g: spearmanr(g["LOO"], g["Shapley"]).statistic)
        data.append(rho.dropna().to_numpy())
        names.append(name)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    for i, d in enumerate(data):
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(d))
        ax.plot(np.full(len(d), i) + jitter, d, "o", color=SHAP, alpha=0.35, ms=4, mec="none")
        ax.plot([i - 0.25, i + 0.25], [np.median(d)] * 2, color=INK, lw=2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("Shapley-LOO rank correlation\nacross blocks, per origin")
    ax.set_ylim(-0.2, 1.05)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_agreement_by_model")


def stability_figure():
    tags = [("HAR", "har"), ("XGBoost", "xgboost"), ("GARCH", "garch"), ("NN", "nn")]
    rows = []
    for name, tag in tags:
        p = C / tag / "summary_stability.csv"
        if p.exists():
            s = pd.read_csv(p, index_col=0).iloc[:, 0]
            rows.append((name, s.get("LOO", np.nan), s.get("Shapley", np.nan)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(len(rows))
    ax.bar(x - 0.19, [r[1] for r in rows], 0.34, color=LOO, label="LOO")
    ax.bar(x + 0.19, [r[2] for r in rows], 0.34, color=SHAP, label="Shapley")
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("rank correlation between\nadjacent origins")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig_stability")


def spy_crossover_figure():
    """SPY: Shapley minus LOO group-removal prediction by deletion size, same window vs next window."""
    tags = [("HAR", "har"), ("XGBoost", "xgboost"), ("GARCH", "garch"), ("Neural network", "nn")]
    present = [(n, t) for n, t in tags if (C / t / "origin_metrics.csv").exists()
               and "lds_in_10" in pd.read_csv(C / t / "origin_metrics.csv", nrows=1).columns]
    if not present:
        return
    fr = [10, 25, 50, 75]
    fig, axes = plt.subplots(1, len(present), figsize=(1.75 * len(present) + 0.6, 2.6), sharey=True, squeeze=False)
    for ax, (name, tag) in zip(axes[0], present):
        m = pd.read_csv(C / tag / "origin_metrics.csv", parse_dates=["origin_target_date"])
        for prefix, color, ls, label in (("lds_in_", SHAP, "-", "same window"), ("lds_", GRAY, (0, (4, 2)), "next window")):
            pts = []
            for f in fr:
                a = m[m.method == "Shapley"].set_index("origin_target_date")[f"{prefix}{f}"].sort_index()
                b = m[m.method == "LOO"].set_index("origin_target_date")[f"{prefix}{f}"].sort_index()
                pts.append(block_bootstrap_ci((a - b).dropna().to_numpy(), np.mean))
            y, lo, hi = zip(*pts)
            ax.fill_between(fr, lo, hi, color=color, alpha=0.15, lw=0)
            ax.plot(fr, y, color=color, ls=ls, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.0, label=label)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.set_xticks(fr)
        ax.set_xlabel("blocks removed (%)")
    axes[0][0].set_ylabel("Shapley minus LOO\n(rank correlation)")
    axes[0][0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_spy_crossover")


if __name__ == "__main__":
    if "--corrected" in sys.argv:        # corrected reruns, written beside the originals
        OUT = REPO_ROOT / "outputs/figures/make_figures/corrected"
        B, C = REPO_ROOT / "outputs/amend/layer_b", REPO_ROOT / "outputs/amend/layer_c"
    for fn in (class_recovery_figure, lds_by_fraction_figure, spy_paired_figure, spy_crossover_figure, spy_ladder_figure, stability_figure):
        fn()
