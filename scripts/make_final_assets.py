"""Numbers, tables and figures for the final write-up, generated from the saved results only.

Writes outputs/tables/make_final_assets/final_numbers.tex (prose macros) and final_*.tex, and outputs/figures/make_final_assets/fig_final_*.pdf and .png.
Authoritative inputs are listed in outputs/RESULTS_MANIFEST.md. No number in the manuscript is typed by hand.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT_T, OUT_F = ROOT / "outputs/tables/make_final_assets", ROOT / "outputs/figures/make_final_assets"
EXP, ORC, S11 = ROOT / "outputs/exp_analysis", ROOT / "outputs/oracle_analysis", ROOT / "outputs/section11_analysis"
LB, LC = ROOT / "outputs/layer_b", ROOT / "outputs/layer_c"
AUDIT, LENGTHS = ROOT / "outputs/audit", ROOT / "outputs/section11/lengths"

# Palette validated with the dataviz validator: blue / orange / aqua pass adjacent and all-pairs gates.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "legend.frameon": False, "savefig.dpi": 300})

MACROS: dict[str, str] = {}


# ----------------------------------------------------------------------------- formatting
def t(v, d=2, sign=False):
    """Number in math mode (proper minus sign)."""
    if v is None or pd.isna(v):
        return "--"
    return f"${v:+.{d}f}$" if sign else f"${v:.{d}f}$"


def pct(v, d=0):
    return "--" if pd.isna(v) else f"${100 * v:.{d}f}\\%$"


def ci(v, lo, hi, d=2, sign=False):
    if pd.isna(v):
        return "--"
    return f"{t(v, d, sign)} ({t(lo, d)} to {t(hi, d)})"


def cell(v, lo, hi, d=2):
    return "--" if pd.isna(v) else f"{t(v, d)} [{t(lo, d)}, {t(hi, d)}]"


def mac(name, text):
    assert name.isalpha(), name
    MACROS[name] = text


def write(name, body):
    OUT_T.mkdir(parents=True, exist_ok=True)
    (OUT_T / f"{name}.tex").write_text(body)


def table(name, spec, header, rows, midrules=()):
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header, r"\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append(r"\midrule")
        lines.append(r)
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(name, "\n".join(lines) + "\n")


def save(fig, name):
    OUT_F.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_F / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_F / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


MODELS = [("HAR", "har", "HAR-RV"), ("XGBoost", "xgb", "XGBoost")]


# ----------------------------------------------------------------------------- Result I
def result1():
    # Redundancy (Layer B, moderate gap 0.5, all-stress window)
    for model, tag, key in (("HAR", "har_v3", "Har"), ("XGBoost", "xgboost_v3", "Xgb")):
        p = pd.read_csv(LB / tag / "paired_summary.csv")
        p = p[(p.forward == "stress") & (p.gap == 0.5)].set_index("episodes")
        for e, w in ((1, "One"), (8, "Eight")):
            mac(f"red{key}Loo{w}", t(p.loc[e, "stress_ratio_loo"]))
            mac(f"red{key}Shap{w}", t(p.loc[e, "stress_ratio_shapley"]))
    # SPY same-window crossover (Layer C)
    for model, tag, key in (("HAR", "har", "Har"), ("XGBoost", "xgboost", "Xgb")):
        s = pd.read_csv(LC / tag / "summary_paired.csv").set_index("metric")
        for m, w in (("lds_in_10", "Ten"), ("lds_in_25", "TwentyFive"), ("lds_in_75", "SeventyFive")):
            mac(f"spy{key}{w}", ci(s.loc[m, "mean_shap_minus_loo"], s.loc[m, "ci_lo"], s.loc[m, "ci_hi"], 3, True))
        mac(f"spy{key}Origins", str(int(s.loc["lds_in_25", "origins"])))
    # H1, H2 with Holm
    h = pd.read_csv(EXP / "primary_holm.csv")
    def holm_p(p):
        return "$<0.01$" if p < 0.01 else t(p, 2)
    for model, tag, key in (("HAR", "har", "Har"), ("XGBoost", "xgb", "Xgb")):
        r = h[(h.hyp == "H1") & (h.model == model)].iloc[0]
        mac(f"hOne{key}", ci(r.est, r.lo, r.hi, 3, True))
        mac(f"hOne{key}P", holm_p(r.p_holm))
        for kind, kk in (("rand", "Rand"), ("contig", "Contig")):
            r = h[(h.hyp == "H2") & (h.model == model) & h.contrast.str.endswith(kind)].iloc[0]
            mac(f"hTwo{key}{kk}", ci(r.est, r.lo, r.hi, 3, True))
            mac(f"hTwo{key}{kk}P", holm_p(r.p_holm))
    # Holm table
    rows = []
    label = {"H1": "H1 reliability", "H2": "H2 size-matched semivalue", "H4": "H4 similarity"}
    contrast = {"H1": "Shapley $-$ Banzhaf", "H2": None, "H4": None}
    for r in h.itertuples():
        c = r.contrast
        if r.hyp == "H2":
            c = "vs best of Shapley, LOO; " + ("random" if c.endswith("rand") else "contiguous") + " deletions"
        elif r.hyp == "H4":
            c = "$\\beta$, " + c.split(", ")[-1]
        else:
            c = "Shapley $-$ Banzhaf split-half reliability"
        rows.append(" & ".join([label[r.hyp], r.model, c, cell(r.est, r.lo, r.hi, 3), t(r.p_holm, 3)]) + r" \\")
    order = sorted(range(len(rows)), key=lambda i: (h.hyp.iloc[i], h.model.iloc[i]))
    table("final_holm", "llllr", r"Hypothesis & Model & Contrast & Estimate [95\% CI] & Holm $p$ \\", [rows[i] for i in order],
          midrules=(2, 6))
    # F / R / T summary
    fid = pd.concat([pd.read_csv(EXP / tag / "fidelity.csv") for _, tag, _ in MODELS])
    rel = pd.concat([pd.read_csv(EXP / tag / "reliability.csv") for _, tag, _ in MODELS])
    rel = rel[rel.window == 0]
    rel = rel[rel.groupby(["model", "index", "method"]).budget_perms.transform("max") == rel.budget_perms]
    rows = []
    for model, tag, name in MODELS:
        for m in ("LOO", "Shapley", "Banzhaf", "Datamodel", "SizeMatched"):
            def avg(window, kind):
                # F: values and effects both from the value window; T: values from the value window, effects one window later.
                return fid[(fid.model == model) & (fid.method == m) & (fid.window == window) & (fid.values_window == 0)
                           & (fid.kind == kind)].groupby("index").rho.mean().mean()
            R = rel[(rel.model == model) & (rel.method == m)].reliability.mean() if m != "SizeMatched" else np.nan
            rows.append(" & ".join([name if m == "LOO" else "", m, t(avg(0, "rand")), t(avg(0, "contig")), t(R),
                                    t(avg(1, "rand")), t(avg(1, "contig"))]) + r" \\")
            mk = {"LOO": "Loo", "Shapley": "Shap", "Banzhaf": "Banz", "Datamodel": "Dm", "SizeMatched": "Sm"}[m]
            for lab, wd in (("F", 0), ("T", 1)):
                for kind, kn in (("rand", "Rand"), ("contig", "Contig")):
                    mac(f"frt{model[0]}{mk}{lab}{kn}", t(avg(wd, kind)))
            if m != "SizeMatched":
                mac(f"frt{model[0]}{mk}R", t(R))
            if m == "Shapley":
                pass
    table("final_frt", "llccccc",
          r"Model & Method & \multicolumn{2}{c}{$F$: fidelity (value window)} & $R$: reproducibility & \multicolumn{2}{c}{$T$: transfer (next window)} \\" "\n"
          r"\cmidrule(lr){3-4}\cmidrule(lr){6-7}" "\n" r" & & random & contiguous & split-half & random & contiguous \\",
          rows, midrules=(5,))
    # Fidelity by deletion size (value window), HAR and XGBoost, random deletions
    rows = []
    for model, tag, name in MODELS:
        for m in ("LOO", "Shapley", "Banzhaf", "Datamodel", "SizeMatched"):
            vals = [fid[(fid.model == model) & (fid.method == m) & (fid.window == 0) & (fid.values_window == 0) & (fid.kind == k) & (fid.f == f)].rho.mean()
                    for k in ("rand", "contig") for f in (10, 25, 50, 75)]
            rows.append(" & ".join([name if m == "LOO" else "", m, *[t(v) for v in vals]]) + r" \\")
    table("final_fidelity_by_f", "llcccccccc",
          r" & & \multicolumn{4}{c}{Random deletions} & \multicolumn{4}{c}{Contiguous deletions} \\" "\n"
          r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}" "\n" r"Model & Method & 10\% & 25\% & 50\% & 75\% & 10\% & 25\% & 50\% & 75\% \\",
          rows, midrules=(5,))
    # Curves
    c = pd.read_csv(EXP / "curves_summary.csv")
    rows = []
    for model, tag, name in MODELS:
        for cls in ("high", "low", "transition", "all"):
            r = c[(c.model == model) & (c.block_class == cls)].iloc[0]
            rows.append(" & ".join([name if cls == "high" else "", cls, str(int(r.curves)), pct(r.share_flat), pct(r.share_smooth),
                                    pct(r.share_sign_changing), cell(r.curvature_R, r.R_lo, r.R_hi, 2), pct(r.share_m0_exact_zero)]) + r" \\")
    table("final_curves", "llrrrrlr",
          r"Model & Block class & Curves & Flat & Smooth & Sign-changing & Curvature $R$ [95\% CI] & $m(0)=0$ \\", rows, midrules=(4,))
    for model, tag, name in MODELS:
        r = c[(c.model == model) & (c.block_class == "all")].iloc[0]
        key = "Har" if model == "HAR" else "Xgb"
        mac(f"curve{key}R", ci(r.curvature_R, r.R_lo, r.R_hi, 2))
        mac(f"curve{key}Smooth", pct(r.share_smooth))
        mac(f"curve{key}Sign", pct(r.share_sign_changing))
        mac(f"curve{key}Flat", pct(r.share_flat))
        mac(f"curve{key}Zero", pct(r.share_m0_exact_zero))
    # Layer C agreement
    for model, tag, key in (("HAR", "har", "Har"), ("XGBoost", "xgboost", "Xgb")):
        s = pd.read_csv(LC / tag / "summary_stability.csv").set_index("Unnamed: 0")
        mac(f"stab{key}Loo", t(s.loc["LOO", "mean_adjacent_origin_rank_corr"]))
        mac(f"stab{key}Shap", t(s.loc["Shapley", "mean_adjacent_origin_rank_corr"]))

    # Figure: curves
    prof = pd.read_csv(EXP / "curves_profile.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5), sharey=True)
    for ax, cls in zip(axes, ("high", "low", "transition")):
        for model, color, mk in (("HAR", BLUE, "o"), ("XGBoost", ORANGE, "s")):
            d = prof[(prof.model == model) & (prof.block_class == cls)]
            ax.plot(d.size_mid, d.mean_norm_m, color=color, marker=mk, ms=3.5, lw=1.6, label=model if model else None)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title({"high": "High-volatility blocks", "low": "Low-volatility blocks", "transition": "Transition blocks"}[cls],
                     fontsize=9, color=INK)
    axes[1].set_xlabel("Share of the other blocks present in the coalition")
    axes[0].set_ylabel("Scaled marginal contribution\n$m_i(k)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "fig_final_curves")


# ----------------------------------------------------------------------------- Result II
def result2():
    for model, tag, key in (("HAR", "har", "Har"), ("XGBoost", "xgb", "Xgb")):
        p = pd.read_csv(EXP / tag / "primary.csv")
        for m, mk in (("Shapley", "Shap"), ("LOO", "Loo")):
            r = p[(p.hyp == "H3") & p.contrast.str.startswith(m)].iloc[0]
            mac(f"hThree{key}{mk}", ci(r.est, r.lo, r.hi, 2))
    h = pd.read_csv(EXP / "primary_holm.csv")
    for model, tag, key in (("HAR", "har", "Har"), ("XGBoost", "xgb", "Xgb")):
        d = pd.read_csv(EXP / tag / "h4.csv")
        for r in d.itertuples():
            mk = "Shap" if r.method == "Shapley" else "Loo"
            mac(f"hFour{key}{mk}", ci(r.beta, r.beta_lo, r.beta_hi, 3, True))
            mac(f"hFour{key}{mk}Gain", ci(r.oos_gain, r.oos_lo, r.oos_hi, 4, True))
            ph = h[(h.hyp == "H4") & (h.model == model) & h.contrast.str.endswith(r.method)].p_holm.iloc[0]
            mac(f"hFour{key}{mk}P", t(ph, 2))
        mac(f"hFour{key}Origins", str(int(d.origins.iloc[0])))
        mac(f"hFour{key}Test", str(int(d.test_origins.iloc[0])))
    mac("hFourMinP", t(h[h.hyp == "H4"].p_holm.min(), 2))
    # H3 and H4 table
    rows = []
    for model, tag, name in MODELS:
        p = pd.read_csv(EXP / tag / "primary.csv")
        for m in ("Shapley", "LOO"):
            r = p[(p.hyp == "H3") & p.contrast.str.startswith(m)].iloc[0]
            d4 = pd.read_csv(EXP / tag / "h4.csv").set_index("method").loc[m]
            ph = h[(h.hyp == "H4") & (h.model == model) & h.contrast.str.endswith(m)].p_holm.iloc[0]
            rows.append(" & ".join([name if m == "Shapley" else "", m, cell(r.est, r.lo, r.hi, 2),
                                    cell(d4.beta, d4.beta_lo, d4.beta_hi, 3), t(ph, 2),
                                    cell(d4.oos_gain, d4.oos_lo, d4.oos_hi, 4)]) + r" \\")
    table("final_h3h4", "llllll",
          r"Model & Method & H3: disattenuated rank corr., window 1 vs.\ 2 & H4: $\beta$ [95\% CI] & Holm $p$ & H4: out-of-sample gain in $R^2$ \\",
          rows, midrules=(2,))
    # H5
    rows = []
    for model, tag, name in MODELS:
        d = pd.read_csv(EXP / tag / "h5.csv").set_index("method")
        b = pd.read_csv(EXP / tag / "h5_vs_baselines.csv").set_index("contrast")
        for m in ("Shapley", "LOO", "StateSimilarity", "Recency"):
            r = d.loc[m]
            vs = ""
            if m == "Shapley":
                x = b.loc["Shapley - StateSimilarity in transition cells"]
                vs = cell(x.est, x.lo, x.hi, 2)
            rows.append(" & ".join([name if m == "Shapley" else "", {"StateSimilarity": "State similarity", "Recency": "Recency"}.get(m, m),
                                    cell(r.rho_no_transition, r.lo_n, r.hi_n, 2), cell(r.rho_transition, r.lo_t, r.hi_t, 2),
                                    cell(r["diff"], r.diff_lo, r.diff_hi, 2), vs]) + r" \\")
        if model == "HAR":
            for m, mk in (("Shapley", "Shap"), ("StateSimilarity", "Sim")):
                r = d.loc[m]
                mac(f"hFiveHar{mk}Still", ci(r.rho_no_transition, r.lo_n, r.hi_n, 2))
                mac(f"hFiveHar{mk}Shift", ci(r.rho_transition, r.lo_t, r.hi_t, 2))
                mac(f"hFiveHar{mk}Diff", ci(r["diff"], r.diff_lo, r.diff_hi, 2, True))
            x = b.loc["Shapley - StateSimilarity in transition cells"]
            mac("hFiveHarVsSim", ci(x.est, x.lo, x.hi, 2, True))
        else:
            r = d.loc["Shapley"]
            mac("hFiveXgbShapStill", ci(r.rho_no_transition, r.lo_n, r.hi_n, 2))
            mac("hFiveXgbShapShift", ci(r.rho_transition, r.lo_t, r.hi_t, 2))
    table("final_h5", "llllll",
          r"Model & Predictor & State persists & State shifts & Difference & Shapley $-$ state similarity, shifts \\", rows, midrules=(4,))


# ----------------------------------------------------------------------------- Result III
def result3():
    comp = {m: pd.read_csv(ORC / f"{m}_comparisons.csv") for m in ("har", "xgboost")}
    def get(model, gap, method, prefix):
        c = comp[model]
        r = c[(c.gap == gap) & (c.method == method) & c.comparison.str.startswith(prefix)].iloc[0]
        return r
    P_RS, P_OR, P_DF = "1 single window", "1 oracle", "1 realized minus"
    P_EV, P_SD, P_ACC = "2 continuations: pairwise", "2 continuations: s.d.", "1 realized window: rank"
    P_MCR, P_MCO = "3 repeated estimation: split-half reliability, realized", "3 repeated estimation: split-half reliability, oracle"
    P_XR, P_XO = "4 consecutive origins: disattenuated rho, realized", "4 consecutive origins: disattenuated rho, oracle"
    rows = []
    for model, key, name in (("har", "Har", "HAR-RV"), ("xgboost", "Xgb", "XGBoost")):
        for gap in (0.0, 0.5, 1.0):
            for method in ("Shapley", "LOO"):
                rs, orr, df = get(model, gap, method, P_RS), get(model, gap, method, P_OR), get(model, gap, method, P_DF)
                xr, xo = get(model, gap, method, P_XR), get(model, gap, method, P_XO)
                rows.append(" & ".join([name if (gap == 0 and method == "Shapley") else "", f"{gap:g}" if method == "Shapley" else "", method,
                                        cell(rs.est, rs.lo, rs.hi), cell(orr.est, orr.lo, orr.hi), cell(df.est, df.lo, df.hi),
                                        t(xr.est), t(xo.est)]) + r" \\")
                if gap == 0.0:
                    mk = "Shap" if method == "Shapley" else "Loo"
                    mac(f"orc{key}{mk}Real", ci(rs.est, rs.lo, rs.hi, 2))
                    mac(f"orc{key}{mk}Orc", ci(orr.est, orr.lo, orr.hi, 2))
                    mac(f"orc{key}{mk}Diff", ci(df.est, df.lo, df.hi, 2, True))
                    mac(f"orc{key}{mk}XoReal", t(xr.est))
                    mac(f"orc{key}{mk}XoOrc", t(xo.est))
                if method == "Shapley" and gap == 0.0:
                    mac(f"orc{key}EvalRel", t(get(model, gap, method, P_EV).est))
                    mac(f"orc{key}EvalSd", t(get(model, gap, method, P_SD).est))
                    mac(f"orc{key}Acc", t(get(model, gap, method, P_ACC).est))
                    mac(f"orc{key}McReal", t(get(model, gap, method, P_MCR).est))
                    mac(f"orc{key}McOrc", t(get(model, gap, method, P_MCO).est))
                if method == "Shapley" and gap == 1.0:
                    mac(f"orc{key}ShapOneOrc", t(orr.est))
                    mac(f"orc{key}ShapOneReal", t(rs.est))
    table("final_oracle", "lllllccc",
          r"Model & Gap & Method & Single realized window & Oracle & Realized $-$ oracle & \multicolumn{2}{c}{Consecutive origins} \\" "\n"
          r"\cmidrule(lr){7-8}" "\n" r" & & & \multicolumn{3}{c}{Disattenuated rank corr., window 1 vs.\ 2 [95\% CI]} & realized & oracle \\",
          rows, midrules=(6,))
    # Empirical comparison
    for model, tag, key in (("HAR", "har", "Har"), ("XGBoost", "xgb", "Xgb")):
        p = pd.read_csv(EXP / tag / "primary.csv")
        r = p[(p.hyp == "H3") & p.contrast.str.startswith("Shapley")].iloc[0]
        mac(f"empH{key}", t(r.est))

    # Figure: oracle stability
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    gaps = [0.0, 0.5, 1.0]
    for ax, (model, key, name) in zip(axes, (("har", "Har", "HAR-RV"), ("xgboost", "Xgb", "XGBoost"))):
        for prefix, color, mk, lab in ((P_OR, BLUE, "o", "Oracle (expected utility)"), (P_RS, ORANGE, "s", "Single realized window")):
            r = [get(model, g, "Shapley", prefix) for g in gaps]
            est, lo, hi = np.array([x.est for x in r]), np.array([x.lo for x in r]), np.array([x.hi for x in r])
            ax.errorbar(gaps, est, yerr=[est - lo, hi - est], color=color, marker=mk, ms=4, lw=1.6, capsize=2, label=lab)
        tag = "har" if model == "har" else "xgb"
        e = pd.read_csv(EXP / tag / "primary.csv")
        e = e[(e.hyp == "H3") & e.contrast.str.startswith("Shapley")].iloc[0]
        ax.errorbar([1.35], [e.est], yerr=[[e.est - e.lo], [e.hi - e.est]], color=GRAY, marker="D", ms=4, lw=1.4, capsize=2, ls="none",
                    label="SPY (H3)")
        ax.set_title(name, fontsize=9, color=INK)
        ax.set_xticks(gaps + [1.35], ["0\n(stationary)", "0.5", "1\n(full break)", "SPY"])
        ax.set_xlabel("Size of the structural break")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Disattenuated rank correlation,\nwindow 1 vs. window 2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "fig_final_oracle")

    # Audit
    a = pd.read_csv(S11 / "audit_power.csv")
    labels = [("real_ordinal", "Single realized window, original ranks (superseded)"),
              ("orc300_ordinal", "Oracle, original ranks (superseded)"),
              ("real_avgties", "Single realized window"),
              ("orc300_avgties", "Oracle (300 continuations)"),
              ("avg20_avgties", "Values from utility averaged over 20 continuations"),
              ("cont20_mean_corr_avgties", "Mean of 20 per-continuation correlations")]
    rows = []
    for method in ("Shapley", "LOO"):
        for v, lab in labels:
            r = a[(a.method == method) & (a.variant == v)].iloc[0]
            rows.append(" & ".join([method if v == labels[0][0] else "", lab, t(r.null_sd, 3), t(r["mean_g1.0"], 3), cell(r["power_g1.0"], r["lo_g1.0"], r["hi_g1.0"], 2),
                                    cell(r["power_g0.5"], r["lo_g0.5"], r["hi_g0.5"], 2)]) + r" \\")
    table("final_audit", "llccll",
          r"Method & Statistic & Null s.d. & Mean score, full break & Power, full break [95\% CI] & Power, half break [95\% CI] \\", rows, midrules=(6,))
    for method, mk in (("Shapley", "Shap"), ("LOO", "Loo")):
        for v, vk in (("real_ordinal", "RealOld"), ("orc300_ordinal", "OrcOld"), ("real_avgties", "RealNew"),
                      ("orc300_avgties", "OrcNew"), ("avg20_avgties", "AvgTwenty"), ("cont20_mean_corr_avgties", "ContTwenty")):
            r = a[(a.method == method) & (a.variant == v)].iloc[0]
            mac(f"aud{mk}{vk}", pct(r["power_g1.0"]))
            mac(f"aud{mk}{vk}Lo", pct(r["lo_g1.0"]))
            mac(f"aud{mk}{vk}Hi", pct(r["hi_g1.0"]))
    d = pd.concat([pd.read_csv(p) for p in sorted(AUDIT.glob("rep_*.csv"))])
    per = d[d.method == "Shapley"].groupby(["gap", "seed"])[["orc300_avgties", "cont20_mean_corr_avgties", "avg20_avgties"]].mean().reset_index()
    for g, gk in ((0.0, "Zero"), (1.0, "One")):
        x = per[per.gap == g]
        o, c_, a20 = x.orc300_avgties.to_numpy(), x.cont20_mean_corr_avgties.to_numpy(), x.avg20_avgties.to_numpy()
        mac(f"audSlopeCont{gk}", t((o @ c_) / (o @ o)))
        mac(f"audSlopeAvg{gk}", t((o @ a20) / (o @ o)))
    mac("audCorrCont", t(np.corrcoef(per.orc300_avgties, per.cont20_mean_corr_avgties)[0, 1]))
    mac("audReps", str(int(d.seed.nunique())))

    # Window length
    L = pd.read_csv(S11 / "lengths.csv")
    rows = []
    for length in (5, 10, 22, 44, 66):
        s, l = L[(L.method == "Shapley") & (L.length == length)].iloc[0], L[(L.method == "LOO") & (L.length == length)].iloc[0]
        rows.append(" & ".join([str(length), cell(s.spearman_real_vs_orc, s.spearman_real_vs_orc_lo, s.spearman_real_vs_orc_hi, 2),
                                cell(l.spearman_real_vs_orc, l.spearman_real_vs_orc_lo, l.spearman_real_vs_orc_hi, 2),
                                t(s.pearson_real_vs_orc), t(s.eval_rel), t(s.spearman_orc_vs_orc22)]) + r" \\")
        mac(f"lenShap{['Five','Ten','TwentyTwo','FortyFour','SixtySix'][(5,10,22,44,66).index(length)]}", t(s.spearman_real_vs_orc))
        mac(f"lenLoo{['Five','Ten','TwentyTwo','FortyFour','SixtySix'][(5,10,22,44,66).index(length)]}", t(l.spearman_real_vs_orc))
    table("final_lengths", "rllccc",
          r"Window & Shapley [95\% CI] & LOO [95\% CI] & Shapley Pearson & Two-window agreement & Oracle vs.\ 22-session \\", rows)
    s5, s66 = L[(L.method == "Shapley") & (L.length == 5)].iloc[0], L[(L.method == "Shapley") & (L.length == 66)].iloc[0]
    mac("lenTargetFive", t(s5.spearman_orc_vs_orc22))
    mac("lenTargetSixtySix", t(s66.spearman_orc_vs_orc22))
    raw = pd.concat([pd.read_csv(p) for p in sorted(LENGTHS.glob("rep_*.csv"))])
    per = raw.groupby(["method", "length", "seed"]).spearman_real_vs_orc.mean().reset_index()
    rng = np.random.default_rng(0)
    def diff(method, a, b):
        w = per[per.method == method].pivot(index="seed", columns="length", values="spearman_real_vs_orc")
        x = (w[a] - w[b]).to_numpy()
        bs = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(2000)]
        return ci(x.mean(), *np.percentile(bs, [2.5, 97.5]), 2, True)
    mac("lenGainShap", diff("Shapley", 66, 5))
    mac("lenGainLoo", diff("LOO", 66, 5))
    w = per.pivot(index=["seed", "length"], columns="method", values="spearman_real_vs_orc").reset_index()
    for length, nm in ((5, "Five"), (66, "SixtySix")):
        g = w[w.length == length]
        x = (g.Shapley - g.LOO).to_numpy()
        bs = [x[rng.integers(len(x), size=len(x))].mean() for _ in range(2000)]
        mac(f"lenShapMinusLoo{nm}", ci(x.mean(), *np.percentile(bs, [2.5, 97.5]), 3, True))
    mac("lenReps", str(int(raw.seed.nunique())))

    # Figure: window length
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    xs = [5, 10, 22, 44, 66]
    for method, color, mk in (("Shapley", BLUE, "o"), ("LOO", ORANGE, "s")):
        d_ = L[L.method == method].sort_values("length")
        axes[0].plot(d_.length, d_.spearman_real_vs_orc, color=color, marker=mk, ms=4, lw=1.6, label=method)
        axes[0].fill_between(d_.length, d_.spearman_real_vs_orc_lo, d_.spearman_real_vs_orc_hi, color=color, alpha=0.15, lw=0)
        axes[1].plot(d_.length, d_.spearman_orc_vs_orc22, color=color, marker=mk, ms=4, lw=1.6, label=method)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.minorticks_off()
        ax.set_xlabel("Evaluation window (sessions)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Rank correlation with oracle values")
    axes[1].set_ylabel("Rank correlation of the oracle with\nthe 22-session oracle")
    axes[0].set_title("Realized-utility values recover the oracle", fontsize=9, color=INK)
    axes[1].set_title("The oracle target barely moves", fontsize=9, color=INK)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig_final_window_length")

    # Variance decomposition
    V = pd.read_csv(S11 / "vardecomp.csv")
    rows = []
    for gap in (0.0, 1.0):
        for method in ("Shapley", "Banzhaf", "LOO"):
            r = V[(V.gap == gap) & (V.method == method)].iloc[0]
            rows.append(" & ".join([f"{gap:g}" if method == "Shapley" else "", method, t(r.n_eff, 0), t(r.rho_bar), t(r.ratio_exact, 2),
                                    t(r.ratio_diag, 3), pct(max(0.0, r.cross_cov_share), 1), t(r.snr), t(r.pred_reliability), t(r.emp_pearson)]) + r" \\")
            key = {"Shapley": "Shap", "Banzhaf": "Banz", "LOO": "Loo"}[method] + ("Zero" if gap == 0 else "One")
            mac(f"vd{key}Ratio", t(r.ratio_exact, 2))
            mac(f"vd{key}Diag", t(r.ratio_diag, 3))
            mac(f"vd{key}Cross", pct(max(0.0, r.cross_cov_share), 0))
            mac(f"vd{key}Neff", t(r.n_eff, 0))
            mac(f"vd{key}Snr", t(r.snr, 2))
            mac(f"vd{key}Pear", t(r.emp_pearson, 3))
            mac(f"vd{key}Pred", t(r.pred_reliability, 2))
            mac(f"vd{key}OneFac", t(r.ratio_onefactor, 2))
            if method == "Shapley":
                mac(f"vdRho{'Zero' if gap == 0 else 'One'}", t(r.rho_bar, 2))
    table("final_vardecomp", "llrrrrrrrr",
          r"Break & Method & $n_{\mathrm{eff}}$ & $\bar\rho$ & Exact / empirical & Independent / empirical & Cross-coalition share & SNR & Predicted reliability & Empirical Pearson \\",
          rows, midrules=(3,))
    mac("vdHistories", str(int(V.histories.iloc[0])))
    mac("vdMaxDevExact", t(max(abs(V.ratio_exact - 1)), 3))


def main():
    result1()
    result2()
    result3()
    body = "% Generated by scripts/make_final_assets.py from saved results. Do not edit.\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}\\xspace}}" for k, v in sorted(MACROS.items())) + "\n"
    write("final_numbers", body)
    print(f"wrote {len(MACROS)} macros, tables and figures")


if __name__ == "__main__":
    if "--corrected" in sys.argv:        # corrected reruns, written beside the originals
        AMEND = ROOT / "outputs/amend"
        EXP, ORC, S11 = AMEND / "exp_analysis", AMEND / "oracle_analysis", AMEND / "section11_analysis"
        LB, LC = AMEND / "layer_b", AMEND / "layer_c"
        AUDIT, LENGTHS = AMEND / "audit", AMEND / "section11/lengths"
        OUT_T, OUT_F = ROOT / "outputs/tables/make_final_assets/corrected", ROOT / "outputs/figures/make_final_assets/corrected"
    main()
