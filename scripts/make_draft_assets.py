"""Tables, figures and number macros for the thesis draft (Parts II and III), generated from saved results.

Writes outputs/tables/make_draft_assets/draft_*.tex (and draft_numbers.tex) and outputs/figures/make_draft_assets/fig_draft_*.pdf.
No number in the new sections is typed by hand: prose uses the macros; tables are generated here.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
DES, HS = ROOT / "outputs/des", ROOT / "outputs/hssr"
TAB, FIG = ROOT / "outputs/tables/make_draft_assets", ROOT / "outputs/figures/make_draft_assets"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#dddcd6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.family": "serif"})

macros = {}


def num(name, value, fmt="{:.3f}"):
    text = fmt.format(value)
    macros[name] = ("\\ensuremath{-}" + text[1:]) if text.startswith("-") else text


def write_tex(name, text):
    (TAB / name).write_text(text)


def tex(s):
    return str(s).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_").replace(">", r"$>$").replace("<", r"$<$")


# ---------------------------------------------------------------- Part II: regime-trimming game
def des():
    eff = {m: pd.read_csv(DES / f"effects_{m}.csv") for m in ("HAR", "XGBoost")}
    inr = {m: pd.read_csv(DES / f"effects_{m}_in-range.csv") for m in ("HAR", "XGBoost")}
    ex = {m: pd.read_csv(DES / f"effects_{m}_excluding_2020.csv") for m in ("HAR", "XGBoost")}
    fp = {m: pd.read_csv(DES / f"null_fp_{m}.csv") for m in ("HAR", "XGBoost")}
    pw = {m: pd.read_csv(DES / f"null_power_{m}.csv") for m in ("HAR", "XGBoost")}
    top = lambda t, arm="remove above p90", st="above p90": t[(t.arm == arm) & (t.test_stratum == st)].iloc[0]
    for m, k in (("HAR", "Har"), ("XGBoost", "Xgb")):
        r = top(eff[m])
        num(f"des{k}TopEffect", r.effect, "{:.3f}"); num(f"des{k}TopNullQ", r.null_q95, "{:.3f}")
        num(f"des{k}TopNullMeanHar", r.null_mean_har, "{:.3f}"); num(f"des{k}TopNullMeanXgb", r.null_mean_xgb, "{:.3f}")
        for variant, t in (("All", eff[m]), ("InRange", inr[m]), ("ExTwenty", ex[m])):
            macros[f"des{k}{variant}Cell"] = str(int(t.important_cellwise.sum())); macros[f"des{k}{variant}Fam"] = str(int(t.important_familywise.sum()))
        macros[f"des{k}Cells"] = str(len(eff[m]))
        num(f"des{k}FpCellMax", fp[m].cellwise_fp_mean.max(), "{:.3f}"); num(f"des{k}FpCellMin", fp[m].cellwise_fp_mean.min(), "{:.3f}")
        num(f"des{k}FpFamMax", fp[m].familywise_any_fp.max(), "{:.3f}"); num(f"des{k}FpFamMin", fp[m].familywise_any_fp.min(), "{:.3f}")
        p3 = pw[m][pw[m].band == 3].groupby("delta")[["cell_power_own", "familywise_power_own"]].mean()
        for d, tag in ((0.1, "One"), (0.2, "Two"), (0.4, "Four")):
            num(f"des{k}PowCell{tag}", p3.loc[d, "cell_power_own"], "{:.2f}"); num(f"des{k}PowFam{tag}", p3.loc[d, "familywise_power_own"], "{:.2f}")
    # attribution numbers
    for m, k in (("HAR", "Har"), ("XGBoost", "Xgb")):
        a = pd.read_csv(DES / f"attribution_{m}.csv").set_index("method")
        for meth in ("LOO", "Shapley", "Banzhaf"):
            num(f"des{k}Fid{meth}", a.loc[meth, "fidelity_spearman"], "{:.2f}"); num(f"des{k}Sum{meth}", a.loc[meth, "sum"], "{:.4f}")
        num(f"des{k}Gain", a.loc["LOO", "v(N)-v(empty)"], "{:.4f}")
        b = pd.read_csv(DES / f"bootstrap_{m}.csv").set_index("method")
        for meth in ("LOO", "Shapley", "Banzhaf"):
            num(f"des{k}Top{meth}", b.loc[meth, "share_draws_same_top_band"], "{:.2f}")

    # extra statistics used in the prose
    from scipy.stats import spearmanr
    feas = pd.read_csv(DES / "feasibility_coalitions.csv").set_index("mask")
    num("desOutsideBox", 1 - feas.loc[7, "share_top_band_days_in_box"], "{:.2f}")
    num("desFullInBox", feas.loc[15, "share_test_days_in_box"], "{:.2f}"); num("desMedianInBox", feas.share_test_days_in_box.median(), "{:.2f}")
    num("desMinInBox", feas.share_test_days_in_box.min(), "{:.2f}"); macros["desMinRows"] = str(int(feas.rows.min()))
    for m, k in (("HAR", "Har"), ("XGBoost", "Xgb")):
        a = pd.read_csv(DES / f"attribution_{m}.csv").set_index("method").iloc[:, :4]
        for x, y, tag in (("LOO", "Shapley", "LooSh"), ("LOO", "Banzhaf", "LooBz"), ("Shapley", "Banzhaf", "ShBz")):
            num(f"des{k}Rank{tag}", spearmanr(a.loc[x], a.loc[y]).statistic, "{:.1f}")
        t = pd.read_csv(DES / f"effects_{m}.csv")
        g = lambda arm, st: t[(t.arm == arm) & (t.test_stratum == st)].iloc[0]
        num(f"des{k}Centre", g("centre 90% (p5-p95)", "all").effect, "{:.4f}"); num(f"des{k}Tails", g("tails only (drop p45-p55)", "all").effect, "{:.4f}")
        num(f"des{k}CentreTop", g("centre 90% (p5-p95)", "above p90").effect, "{:.3f}")
        num(f"des{k}BottomOwn", g("remove below p10", "below p10").effect, "{:.4f}")
        num(f"des{k}MidHighAll", g("remove p50-p90", "all").effect, "{:.4f}"); num(f"des{k}MidHighAllNull", g("remove p50-p90", "all").null_q95, "{:.4f}")
        it = pd.read_csv(DES / f"interaction_{m}.csv").set_index("test_stratum")
        num(f"des{k}InterTop", it.loc["above p90", "interaction"], "{:.4f}"); num(f"des{k}InterTopHi", it.loc["above p90", "null_hi"], "{:.4f}")
        macros[f"des{k}InterOut"] = str(int(it.outside_null.sum()))
        sm = pd.read_csv(DES / f"size_matched_{m}.csv").set_index("arm")
        num(f"des{k}RandP", sm.loc["remove above p90", "random_p95"], "{:.4f}"); num(f"des{k}CentreRandP", sm.loc["centre 90% (p5-p95)", "random_p95"], "{:.4f}")
        num(f"des{k}CentreRows", sm.loc["centre 90% (p5-p95)", "rows_removed"], "{:.0f}")
        tr = pd.read_csv(DES / f"transfer_{m}.csv")
        for meth in ("LOO", "Shapley", "Banzhaf"):
            num(f"des{k}Transfer{meth}", tr[(tr.method == meth) & (tr.scored_on.str.contains("next"))].spearman.iloc[0], "{:.2f}")
    # fidelity across cutpoint specifications (D8)
    for suf, tag in (("_cuts5-50-95", "A"), ("_cuts33-67", "B"), ("_cuts10-30-70-90", "C")):
        a = pd.read_csv(DES / f"attribution_XGBoost{suf}.csv").set_index("method")
        for meth in ("LOO", "Shapley"):
            num(f"desXgbFid{tag}{meth}", a.loc[meth, "fidelity_spearman"], "{:.2f}")
        t = pd.read_csv(DES / f"effects_XGBoost{suf}.csv"); t2 = pd.read_csv(DES / f"effects_HAR{suf}.csv")
        for nm, tt in (("Xgb", t), ("Har", t2)):
            top_arm = [x for x in tt.arm.unique() if x.startswith("remove above")][0]
            r = tt[(tt.arm == top_arm) & (tt.test_stratum == top_arm.replace("remove ", ""))].iloc[0]
            macros[f"des{nm}Spec{tag}Fam"] = "family-wise" if r.important_familywise else ("cell-wise only" if r.important_cellwise else "not flagged")
    # effects table: arms x (all days, top-band days) for both models
    arms = list(eff["HAR"].arm.unique())
    rows = []
    for arm in arms:
        cells = []
        for m in ("HAR", "XGBoost"):
            for st in ("all", "above p90"):
                r = top(eff[m], arm, st)
                flag = r"$^{\dagger\dagger}$" if r.important_familywise else (r"$^{\dagger}$" if r.important_cellwise else "")
                cells.append(f"{r.effect:.4f}{flag} ({r.null_q95:.4f})" if m == "HAR" else f"{r.effect:.3f}{flag} ({r.null_q95:.3f})")
        rows.append(f"{tex(arm)} & " + " & ".join(cells) + r" \\")
    write_tex("draft_des_effects.tex", "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{HAR-RV} & \\multicolumn{2}{c}{XGBoost} \\\\\n"
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nRemoved training rows & all test days & VIX $>$ p90 days & all test days & VIX $>$ p90 days \\\\\n\\midrule\n"
              + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # calibration table
    r2 = []
    for m in ("HAR", "XGBoost"):
        f = fp[m]
        p3 = pw[m][pw[m].band == 3].groupby("delta")[["cell_power_own", "familywise_power_own"]].mean()
        r2.append(f"{m} & {f.cellwise_fp_mean.min():.3f}--{f.cellwise_fp_mean.max():.3f} & {f.familywise_any_fp.min():.3f}--{f.familywise_any_fp.max():.3f} & "
                  f"{p3.loc[0.1, 'cell_power_own']:.2f} / {p3.loc[0.1, 'familywise_power_own']:.2f} & {p3.loc[0.2, 'cell_power_own']:.2f} / {p3.loc[0.2, 'familywise_power_own']:.2f} & "
                  f"{p3.loc[0.4, 'cell_power_own']:.2f} / {p3.loc[0.4, 'familywise_power_own']:.2f} \\\\")
    write_tex("draft_des_calibration.tex", "\\begin{tabular}{lccccc}\n\\toprule\n & False-positive rate & Any flag under null & \\multicolumn{3}{c}{Power for a top-band shift of (cell / family-wise)} \\\\\n"
              "\\cmidrule(lr){4-6}\nModel & per cell & (family-wise) & 0.1 & 0.2 & 0.4 \\\\\n\\midrule\n" + "\n".join(r2) + "\n\\bottomrule\n\\end{tabular}\n")
    # attribution table
    r3 = []
    for m in ("HAR", "XGBoost"):
        a = pd.read_csv(DES / f"attribution_{m}.csv")
        for r in a.itertuples():
            r3.append(f"{m if r.method == 'LOO' else ''} & {r.method} & " + " & ".join(f"{getattr(r, c):.4f}" if m == "HAR" else f"{getattr(r, c):.3f}" for c in ("_2", "_3", "_4", "_5")) +
                      f" & {r.sum:.4f} & {r.fidelity_spearman:.2f} \\\\")
    cols = pd.read_csv(DES / "attribution_HAR.csv").columns.tolist()
    write_tex("draft_des_attribution.tex", "\\begin{tabular}{llcccccc}\n\\toprule\nModel & Method & " + " & ".join(tex(c) for c in cols[1:5]) + " & Sum & Fidelity \\\\\n\\midrule\n" + "\n".join(r3).replace("\\\\\nXGBoost", "\\\\\n\\midrule\nXGBoost") + "\n\\bottomrule\n\\end{tabular}\n")

    # figure: effects versus calibrated null threshold on the top-VIX stratum
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    order = ["remove below p10", "remove p10-p50", "remove p50-p90", "remove above p90", "centre 90% (p5-p95)", "tails only (drop p45-p55)", "remove both tails (<p10 and >p90)"]
    for ax, m in zip(axes, ("HAR", "XGBoost")):
        y = np.arange(len(order))[::-1]
        for yi, arm in zip(y, order):
            r = top(eff[m], arm, "above p90")
            ax.plot([0, r.effect], [yi, yi], color=GRID, lw=1.2, zorder=1)
            ax.scatter([r.null_q95], [yi], marker="|", s=90, color=ORANGE, zorder=3, linewidths=1.8)
            ax.scatter([r.effect], [yi], s=34, zorder=4, facecolor=BLUE if r.important_familywise else "white", edgecolor=BLUE, linewidths=1.3)
        ax.set_yticks(y); ax.set_yticklabels([o.replace("remove both tails (<p10 and >p90)", "remove both tails") for o in order])
        ax.set_xlabel("QLIKE increase on VIX $>$ p90 test days"); ax.set_title(m, fontsize=9, loc="left", color=INK); ax.grid(axis="y", visible=False)
    axes[0].scatter([], [], s=34, facecolor=BLUE, edgecolor=BLUE, label="effect, family-wise important"); axes[0].scatter([], [], s=34, facecolor="white", edgecolor=BLUE, label="effect, not family-wise")
    axes[0].scatter([], [], marker="|", s=90, color=ORANGE, linewidths=1.8, label="calibrated null 95th percentile")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.legend(h, l, frameon=False, fontsize=7.5, loc="lower center", ncol=3)
    fig.savefig(FIG / "fig_draft_des_effects.pdf"); plt.close(fig)


# ---------------------------------------------------------------- Part III: sample selection
def hssr():
    pol = pd.read_csv(HS / "final_policy_losses.csv").set_index("policy")
    pair = pd.read_csv(HS / "final_pairwise.csv").set_index("a_better_than_b")
    mcs = pd.read_csv(HS / "final_mcs.csv")
    sw = json.loads((HS / "final_switches.json").read_text())
    tune = json.loads((HS / "dev_tuning.json").read_text())
    sim = pd.read_csv(HS / "sim_summary.csv")
    rel = pd.read_csv(HS / "final_reliability.csv")
    st = pd.read_csv(HS / "final_state.csv").set_index("state")
    for p in ("expanding", "roll250", "roll500", "roll1000", "combination", "adaptive", "conservative"):
        nm = {"roll250": "RollTwoFifty", "roll500": "RollFiveHundred", "roll1000": "RollThousand"}.get(p, p.capitalize())
        num(f"hs{nm}Loss", pol.loc[p, "mean_qlike"], "{:.4f}")
    for key, name in (("adaptive vs expanding", "AdaptExp"), ("adaptive vs roll500", "AdaptRollFiveHundred"), ("adaptive vs combination", "AdaptComb"),
                      ("roll500 vs expanding", "RollFiveHundredExp"), ("combination vs expanding", "CombExp")):
        r = pair.loc[key]
        num(f"hs{name}", r.mean_diff, "{:.4f}"); num(f"hs{name}Lo", r.ci_lo, "{:.4f}"); num(f"hs{name}Hi", r.ci_hi, "{:.4f}"); num(f"hs{name}P", r.dm_hln_p, "{:.3f}")
    num("hsSwitchEvents", sw["switch_events"], "{:.0f}"); num("hsSwitchGain", sw["mean_gain"], "{:.3f}"); num("hsSwitchPos", sw["share_positive"], "{:.2f}")
    macros["hsTauStar"] = f"{tune['tau_star']:g}"; macros["hsBestStatic"] = tune["best_static_dev"].replace("_", " ")
    num("hsDevOrigins", tune["dev_origins"], "{:.0f}")
    s1 = sim[(sim.validation == 250)].set_index(["gap", "phase"])
    num("hsSimNoBreakAdaptExp", s1.loc[(0.0, ">250 after"), "adapt_minus_expanding"], "{:.4f}")
    num("hsSimFullLateGain", s1.loc[(1.0, ">250 after"), "adapt_minus_expanding"], "{:.4f}")
    num("hsSimFullEarlyGain", s1.loc[(1.0, "0-250 after"), "adapt_minus_expanding"], "{:.4f}")
    num("hsSimFullLateAcc", s1.loc[(1.0, ">250 after"), "accuracy"], "{:.2f}"); num("hsSimNoBreakAcc", s1.loc[(0.0, ">250 after"), "accuracy"], "{:.2f}")
    num("hsSimFullLateSep", s1.loc[(1.0, ">250 after"), "oracle_separation"], "{:.4f}")
    num("hsSimFullLateRegretAd", s1.loc[(1.0, ">250 after"), "regret_adaptive"], "{:.4f}"); num("hsSimFullLateRegretExp", s1.loc[(1.0, ">250 after"), "regret_expanding"], "{:.4f}")
    num("hsStateHigh", st.loc["high", "adaptive_gain_vs_expanding"], "{:.4f}"); num("hsStateLow", st.loc["low", "adaptive_gain_vs_expanding"], "{:.4f}")
    # tables
    names = {"expanding": "Expanding", "roll250": "Rolling 250", "roll500": "Rolling 500", "roll1000": "Rolling 1,000", "combination": "Equal-weight combination",
             "adaptive": "Adaptive selector ($V=250$)", "conservative": "Conservative selector ($\\tau=3$)"}
    rows = [f"{names[p]} & {pol.loc[p, 'mean_qlike']:.4f} & {pol.loc[p, 'mse_variance_x1e8']:.3f} \\\\" for p in names]
    write_tex("draft_hs_losses.tex", "\\begin{tabular}{lcc}\n\\toprule\nPolicy & Mean QLIKE & Variance-scale MSE ($\\times10^{8}$) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    lab = {"adaptive vs expanding": "Adaptive vs expanding", "adaptive vs roll500": "Adaptive vs rolling 500", "adaptive vs combination": "Adaptive vs combination",
           "combination vs expanding": "Combination vs expanding", "roll500 vs expanding": "Rolling 500 vs expanding", "roll250 vs roll1000": "Rolling 250 vs rolling 1,000"}
    rows = [f"{lab[k]} & {pair.loc[k, 'mean_diff']:.4f} & [{pair.loc[k, 'ci_lo']:.4f}, {pair.loc[k, 'ci_hi']:.4f}] & {pair.loc[k, 'dm_hln_p']:.3f} \\\\" for k in lab]
    write_tex("draft_hs_pairs.tex", "\\begin{tabular}{lccc}\n\\toprule\nComparison & Mean difference & 95\\% interval & DM--HLN $p$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    phases = [">250 after", "0-250 after", "before break"]
    rows = []
    for g in (0.0, 0.5, 1.0):
        for ph, pl in zip(["before break", "0-250 after", ">250 after"], ["before", "0--250 after", "$>$250 after"]):
            r = s1.loc[(g, ph)]
            rows.append(f"{g:g} & {pl} & {r.oracle_separation:.4f} & {r.accuracy:.2f} & {r.adapt_minus_expanding:+.4f} & {r.adapt_minus_combination:+.4f} \\\\")
        if g != 1.0:
            rows.append("\\midrule")
    write_tex("draft_hs_sim.tex", "\\begin{tabular}{llcccc}\n\\toprule\nBreak size & Phase & Oracle separation & Picks best rule & Adaptive $-$ expanding & Adaptive $-$ combination \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # figures
    from run_hssr_final import policy_losses, prepare
    from src.sample_rules import FINAL_TEST_START, RULES
    fc = policy_losses(prepare(RULES, 250), 250, tune["tau_star"], tune["best_static_dev"], RULES)
    test = fc[fc.target_date >= FINAL_TEST_START].dropna(subset=["adaptive", "conservative"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for col, label, c in (("roll500", "Rolling 500", ORANGE), ("combination", "Combination", AQUA), ("adaptive", "Adaptive selector", BLUE)):
        cum = (test["loss_" + col] - test["loss_expanding"]).cumsum()
        ax.plot(test.target_date, cum, color=c, lw=1.6, label=label)
        ax.text(test.target_date.iloc[-1], cum.iloc[-1], "  " + label, color=INK, va="center", fontsize=7.5)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("Cumulative QLIKE minus expanding\n(positive = worse than expanding)"); ax.set_xlim(test.target_date.iloc[0], test.target_date.iloc[-1] + pd.Timedelta(days=330))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2018, 2023)]); ax.set_xticklabels(range(2018, 2023))
    ax.grid(axis="x", visible=False); fig.tight_layout(); fig.savefig(FIG / "fig_draft_hs_cumulative.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    x = np.arange(3)
    for g, c in ((0.0, BLUE), (0.5, ORANGE), (1.0, AQUA)):
        y = [s1.loc[(g, ph), "adapt_minus_expanding"] for ph in ["before break", "0-250 after", ">250 after"]]
        ax.plot(x, y, color=c, lw=1.6, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.0)
        ax.text(2.06, y[-1], f"break size {g:g}", color=INK, va="center", fontsize=7.5)
    ax.axhline(0, color=MUTED, lw=0.8); ax.set_xticks(x); ax.set_xticklabels(["before break", "0 to 250 sessions\nafter break", "over 250 sessions\nafter break"])
    ax.set_xlim(-0.2, 2.9); ax.set_ylabel("Expected QLIKE gain of the adaptive\nselector over expanding"); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_draft_hs_sim.pdf"); plt.close(fig)


if __name__ == "__main__":
    des(); hssr()
    lines = ["% Generated by scripts/make_draft_assets.py. Do not edit."] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    (TAB / "draft_numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(macros)} macros; tables and figures written")
