"""The three figures shown in README.md, from saved results.

Reads outputs/amend/summary/transfer_cells.csv, outputs/amend/oracle_analysis/{har,xgboost}_comparisons.csv and
outputs/amend/section11_analysis/lengths.csv. Writes outputs/figures/make_readme_figures/
fig_fidelity_transfer.{png,pdf}, fig_oracle.{png,pdf} and fig_window_length.{png,pdf}. Nothing is recomputed.

    python scripts/make_readme_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "amend"
FIG = REPO / "outputs" / "figures" / "make_readme_figures"
FIG.mkdir(parents=True, exist_ok=True)


# Black and white only: every mark is black; methods differ by marker shape and line style, and open versus
# filled markers carry the second distinction in each figure.
INK = "black"
COLOR = {"LOO": INK, "Shapley": INK, "Banzhaf": INK}
MARKER = {"LOO": "o", "Shapley": "s", "Banzhaf": "^"}
LINESTYLE = {"LOO": "-", "Shapley": "--", "Banzhaf": ":"}
REF_LINE = dict(color=INK, lw=0.6, ls=(0, (1, 2)))  # dotted zero line
GRID = dict(color=INK, lw=0.3, alpha=1.0, ls=(0, (1, 4)))  # sparse dotted grid
METHODS = ["LOO", "Shapley", "Banzhaf"]



def read(rel, corrected=True):
    d = pd.read_csv(OUT / rel)
    if corrected and "conversion" in d.columns:
        d = d[d["conversion"] == "corrected"].copy()
    return d



def fig_fidelity_transfer():
    t = read("summary/transfer_cells.csv")
    p = t[t.primary]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, model in zip(axes, ("HAR", "XGBoost")):
        for j, m in enumerate(METHODS):
            s = p[(p.model == model) & (p.method == m)]
            for k, (col, filled) in enumerate((("same_window", True), ("next_windows", False))):
                x = j + (-0.17 if k == 0 else 0.17) + rng.uniform(-0.05, 0.05, len(s))
                ax.scatter(x, s[col], s=16, marker=MARKER[m],
                           facecolors=COLOR[m] if filled else "white", edgecolors=COLOR[m], linewidths=1.0, zorder=3)
        ax.axhline(0, zorder=1, **REF_LINE)
        ax.set_xticks(range(3), METHODS)
        ax.set_title(model, fontsize=10)
        ax.set_ylim(-0.15, 1.0)
        ax.grid(axis="y", **GRID)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Rank correlation with removal effects")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=INK, markerfacecolor=INK, label="Same window (filled)"),
               Line2D([], [], marker="o", ls="", color=INK, markerfacecolor="white", label="Later windows (open)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_fidelity_transfer.{ext}", dpi=200)
    plt.close(fig)


def fig_oracle():
    h = pd.read_csv(OUT / "oracle_analysis/har_comparisons.csv")
    x = pd.read_csv(OUT / "oracle_analysis/xgboost_comparisons.csv")
    d = pd.concat([h, x])
    key = {
        "1 single window: disattenuated rho(window1,window2), realized": "ww_real",
        "1 oracle: disattenuated rho(window1,window2)": "ww_orc",
        "1 realized window: rank corr with oracle values": "agree",
        "4 consecutive origins: disattenuated rho, realized": "co_real",
        "4 consecutive origins: disattenuated rho, oracle": "co_orc",
        "3 repeated estimation: split-half reliability, realized": "rel",
    }
    d = d[d.comparison.isin(key)].assign(k=lambda z: z.comparison.map(key))
    rows = []
    # Figure: realized against oracle stability, and agreement with the oracle by break size.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    ax = axes[0]
    labels, xs = [], 0
    for model in ("HAR", "XGBoost"):
        for m in ("LOO", "Shapley"):
            s = d[(d.model == model) & (d.gap == 0.0) & (d.method == m)].set_index("k")
            for k, filled, dx in (("ww_real", False, -0.15), ("ww_orc", True, 0.15)):
                e, lo, hi = s.loc[k, ["est", "lo", "hi"]]
                ax.errorbar(xs + dx, e, yerr=[[e - lo], [hi - e]], fmt=MARKER[m], color=COLOR[m],
                            mfc=COLOR[m] if filled else "white", ms=6, capsize=0, lw=1)
            labels.append(f"{model}\n{m}")
            xs += 1
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylim(-0.1, 1.0)
    ax.axhline(0, **REF_LINE)
    ax.set_ylabel("Rank correlation, window 1 to window 2")
    ax.set_title("No break: realized (open) and oracle (filled)", fontsize=9)
    ax = axes[1]
    # HAR: solid line, filled markers; XGBoost: dashed line, open markers. Method by marker shape.
    for model, ls, filled in (("HAR", "-", True), ("XGBoost", "--", False)):
        for m in ("LOO", "Shapley"):
            s = d[(d.model == model) & (d.method == m) & (d.k == "agree")].sort_values("gap")
            ax.errorbar(s.gap, s.est, yerr=[s.est - s.lo, s.hi - s.est], fmt=MARKER[m], ls=ls, color=COLOR[m],
                        mfc=COLOR[m] if filled else "white", ms=5, lw=1.0, capsize=2, label=f"{model} {m}")
    ax.set_xticks([0, 0.5, 1.0], ["None", "Half", "Full"])
    ax.set_xlabel("Size of break in the history")
    ax.set_ylabel("Rank correlation with oracle values")
    ax.set_ylim(0, 0.7)
    ax.set_title("One realized window against the oracle", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    for a in axes:
        a.grid(axis="y", **GRID)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_oracle.{ext}", dpi=200)
    plt.close(fig)


def fig_window_length():
    L = pd.read_csv(OUT / "section11_analysis/lengths.csv")
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for m in ("LOO", "Shapley"):
        s = L[L.method == m]
        ax.errorbar(s.length, s.spearman_real_vs_orc, yerr=[s.spearman_real_vs_orc - s.spearman_real_vs_orc_lo,
                                                            s.spearman_real_vs_orc_hi - s.spearman_real_vs_orc],
                    fmt=MARKER[m], ls=LINESTYLE[m], color=COLOR[m], mfc=COLOR[m] if m == "LOO" else "white",
                    ms=5, lw=1.0, capsize=2, label=m)
    ax.set_xticks([5, 10, 22, 44, 66])
    ax.set_xlabel("Length of the realized evaluation window (sessions)")
    ax.set_ylabel("Rank correlation with oracle values")
    ax.set_ylim(0, 0.35)
    ax.grid(axis="y", **GRID)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_window_length.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_fidelity_transfer()
    fig_oracle()
    fig_window_length()
    print(f"wrote figures to {FIG.relative_to(REPO)}")
