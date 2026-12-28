"""LaTeX tables generated from saved results (no hand-typed numbers). Writes outputs/tables/make_tables/."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

OUT = REPO_ROOT / "outputs/tables/make_tables"
B, C = REPO_ROOT / "outputs/layer_b", REPO_ROOT / "outputs/layer_c"
SIM = {"HAR": "har_v3", "XGBoost": "xgboost_v3", "GARCH": "garch_v3"}


GARCH_B, GARCH_C = B, C                  # GARCH forecasts variance directly, so corrected tables reuse its runs


def source(root, tag):
    if tag.startswith("garch") and not (root / tag).exists():
        return (GARCH_B if root.name == "layer_b" else GARCH_C) / tag
    return root / tag


def f(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def ci(point, lo, hi, d=3):
    if pd.isna(point):
        return "--"
    return f"{point:.{d}f}" + ("" if pd.isna(lo) else f" [{lo:.{d}f}, {hi:.{d}f}]")


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(body)
    print("wrote", name)


def sim_table():
    """Simulation, all-stress forward window: class recovery and paired Shapley-minus-LOO by cell."""
    blocks = []
    for model, tag in SIM.items():
        p = source(B, tag) / "paired_summary.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p)
        s = s[s.forward == "stress"].sort_values(["gap", "episodes"])
        for r in s.itertuples():
            rec = [getattr(r, f"stress_ratio_{m}", np.nan) for m in ("loo", "shapley", "banzhaf")]
            blocks.append(" & ".join([model, f"{r.gap:g}", str(r.episodes), *[f(x) for x in rec],
                                      ci(r.removal_auc_shap_minus_loo, r.removal_auc_ci_lo, r.removal_auc_ci_hi),
                                      f(r.removal_auc_shap_better_rate, 2),
                                      f(r.lds_25_shap_minus_loo, 3), f(r.lds_75_shap_minus_loo, 3)]) + r" \\")
    if not blocks:
        return
    head = (r"\begin{tabular}{lrrrrrlrrr}" "\n" r"\toprule" "\n"
            r"Model & Gap & Episodes & \multicolumn{3}{c}{Stress effect recovered} & Removal-curve diff. & Shapley better & \multicolumn{2}{c}{Rank-corr.\ diff.} \\" "\n"
            r"\cmidrule(lr){4-6}\cmidrule(lr){9-10}" "\n"
            r" & & & LOO & Shapley & Banzhaf & Shapley $-$ LOO [95\% CI] & rate & 25\% & 75\% \\" "\n" r"\midrule" "\n")
    write("sim_results", head + "\n".join(blocks) + "\n" + r"\bottomrule" "\n" r"\end{tabular}" "\n")


def sim_group_table():
    rows = []
    for model, tag in SIM.items():
        p = source(B, tag) / "replications.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[d.method == "LOO"]
        for (gap, fwd), g in d.groupby(["gap", "forward"]):
            if fwd != "stress":
                continue
            diff = g["group_mae_shapley"] - g["group_mae_loo"]
            rows.append(" & ".join([model, f"{gap:g}", f(g["label_recall"].mean(), 2), f(g["group_loo_gap_share"].median(), 2),
                                    f((g["group_loo_gap_share"] > 0).mean(), 2), f((diff < 0).mean(), 2)]) + r" \\")
    if rows:
        write("sim_group", (r"\begin{tabular}{lrrrrr}" "\n" r"\toprule" "\n"
                            r"Model & Gap & Label recall & LOO gap / gain & Complement share & Shapley lower error \\" "\n"
                            r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"))


SPY = [("HAR", "har"), ("XGBoost", "xgboost"), ("XGBoost, richer features", "xgboost_rich"), ("GARCH", "garch"),
       ("Neural network", "nn"), ("Neural network, richer features", "nn_rich")]


def spy_table():
    rows = []
    for name, tag in SPY:
        p = source(C, tag) / "summary_paired.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p).set_index("metric")
        origins = int(s["origins"].iloc[0])
        metrics = ("lds_in_25", "lds_in_75", "lds_25", "lds_75", "removal_auc")
        cells = [ci(s.loc[m, "mean_shap_minus_loo"], s.loc[m, "ci_lo"], s.loc[m, "ci_hi"]) if m in s.index else "--" for m in metrics]
        rows.append(" & ".join([name, str(origins), *cells]) + r" \\")
    if rows:
        write("spy_paired", (r"\begin{tabular}{lrlllll}" "\n" r"\toprule" "\n"
                             r" & & \multicolumn{2}{c}{Same window} & \multicolumn{3}{c}{Next window (out of time)} \\" "\n"
                             r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}" "\n"
                             r"Model & Origins & 25\% removed & 75\% removed & 25\% removed & 75\% removed & Removal curve \\" "\n"
                             r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"))


def spy_recovery_table():
    rows = []
    for name, tag in SPY:
        p = source(C, tag) / "summary_class_recovery.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p).set_index("method")
        cells = [ci(s.loc[m, "slope"], s.loc[m, "ci_lo"], s.loc[m, "ci_hi"], 2) if m in s.index else "--" for m in ("LOO", "Shapley", "Banzhaf")]
        rows.append(" & ".join([name, *cells]) + r" \\")
    if rows:
        write("spy_recovery", (r"\begin{tabular}{llll}" "\n" r"\toprule" "\n"
                               r"Model & LOO & Shapley & Banzhaf \\" "\n" r"\midrule" "\n" + "\n".join(rows) + "\n"
                               r"\bottomrule" "\n" r"\end{tabular}" "\n"))


def spy_group_table():
    rows = []
    for name, tag in SPY:
        p = source(C, tag) / "summary_group.csv"
        if not p.exists():
            continue
        s = pd.read_csv(p).iloc[0]
        rows.append(" & ".join([name, str(int(s["origins"])), ci(s["mae_shapley_minus_loo"], s["ci_lo"], s["ci_hi"], 4),
                                f(s["median_loo_gap_share"], 2), f(s["share_origins_complements"], 2)]) + r" \\")
    if rows:
        write("spy_group", (r"\begin{tabular}{lrlrr}" "\n" r"\toprule" "\n"
                            r"Model & Origins & Error diff., Shapley $-$ LOO [95\% CI] & LOO gap / gain & Complement share \\" "\n"
                            r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"))


def agreement_table():
    """Median per-origin Spearman agreement between Shapley and LOO block values, and cross-origin stability."""
    from scipy.stats import spearmanr
    rows = []
    for name, tag in SPY:
        v = source(C, tag) / "block_values.csv"
        if not v.exists():
            continue
        d = pd.read_csv(v)
        d = d[d.method.isin(["LOO", "Shapley"])].pivot_table(index=["origin_target_date", "block_id"], columns="method", values="value")
        rho = d.groupby(level=0).apply(lambda g: spearmanr(g["LOO"], g["Shapley"]).statistic).dropna()
        st = pd.read_csv(source(C, tag) / "summary_stability.csv", index_col=0).iloc[:, 0] if (source(C, tag) / "summary_stability.csv").exists() else {}
        rows.append(" & ".join([name, str(len(rho)), f(rho.median(), 2), f"{rho.quantile(0.25):.2f}--{rho.quantile(0.75):.2f}",
                                f(st.get("LOO", np.nan), 2), f(st.get("Shapley", np.nan), 2)]) + r" \\")
    if rows:
        write("agreement", (r"\begin{tabular}{lrrrrr}" "\n" r"\toprule" "\n"
                            r"Model & Origins & Median Shapley--LOO rank corr. & Interquartile range & LOO stability & Shapley stability \\" "\n"
                            r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"))


def noise_table():
    """NN seed-noise study: reproducibility of block values across independent seed sets."""
    r, u = C / "nn_noise" / "reliability.csv", C / "nn_noise" / "utility_noise.csv"
    if not (r.exists() and u.exists()):
        return
    rel = pd.read_csv(r).pivot_table(index=["origin", "network"], columns="method", values="rank_correlation_between_seed_sets")
    un = pd.read_csv(u).set_index("origin")
    rows = []
    for (origin, network), row in rel.iterrows():
        single = network == "single network"
        loo_effect = un.loc[origin, "median_abs_loo_single" if single else "median_abs_loo_ensemble"]
        rows.append(" & ".join([str(origin), network, f(row["loo"], 2), f(row["shapley"], 2), f(loo_effect, 4),
                                f(abs(un.loc[origin, "full_utility_single_A"] - un.loc[origin, "full_utility_single_B"]), 4) if single else "--"]) + r" \\")
    write("nn_noise", (r"\begin{tabular}{llrrrr}" "\n" r"\toprule" "\n"
                       r"Origin & Network & LOO reliability & Shapley reliability & Median $|$LOO$|$ & Seed-to-seed utility gap \\" "\n"
                       r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"))


def robustness_table():
    """HAR on SPY: sensitivity to block size, value-window length and regime-label rule."""
    runs = [("har", "Baseline (22-session blocks and window, terciles)"), ("har_block44", "44-session blocks"), ("har_block11", "11-session blocks"),
            ("har_h11", "11-session window"), ("har_h44", "44-session window"), ("har_kmeans", "k-means regime labels")]
    rows = []
    for tag, label in runs:
        sp, gp = source(C, tag) / "summary_paired.csv", C / tag / "summary_group.csv"
        if not (sp.exists() and gp.exists()):
            continue
        sm, g = pd.read_csv(sp).set_index("metric"), pd.read_csv(gp).iloc[0]
        c = lambda m: ci(sm.loc[m, "mean_shap_minus_loo"], sm.loc[m, "ci_lo"], sm.loc[m, "ci_hi"])
        rows.append(" & ".join([label, str(int(sm["origins"].iloc[0])), c("lds_in_25"), c("lds_in_75"), c("lds_75"),
                                ci(g["mae_shapley_minus_loo"], g["ci_lo"], g["ci_hi"], 4)]) + r" \\")
    if rows:
        write("robustness", (r"\begin{tabular}{lrllll}" "\n" r"\toprule" "\n"
                             r" & & \multicolumn{2}{c}{Same window} & Next window & 3-group test \\" "\n"
                             r"\cmidrule(lr){3-4}" "\n"
                             r"Variant & Origins & 25\% removed & 75\% removed & 75\% removed & Error diff. \\" "\n"
                             r"\midrule" "\n" + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"))


if __name__ == "__main__":
    if "--corrected" in sys.argv:        # corrected reruns, written beside the originals
        OUT = REPO_ROOT / "outputs/tables/make_tables/corrected"
        B, C = REPO_ROOT / "outputs/amend/layer_b", REPO_ROOT / "outputs/amend/layer_c"
    for fn in (sim_table, sim_group_table, spy_table, spy_recovery_table, spy_group_table, agreement_table, noise_table, robustness_table):
        fn()
