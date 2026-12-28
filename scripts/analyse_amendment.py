"""Apply the decision rules of docs/AMENDMENT_2026-11-29.md and write side-by-side tables.

Every rule is evaluated on the corrected results and, for comparison, on the uncorrected ones with the same code.
Parts whose inputs are missing are reported and skipped. Output: outputs/amend/summary/*.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.analyse_exp import holm
from scripts.analyse_weekly import contrast
from scripts.summarise_layer_c import stability
from src.exp_analysis import load, rho, shapley
from src.stats import default_block_length, stationary_bootstrap_indices

OUT = ROOT / "outputs/amend/summary"
AMEND = ROOT / "outputs/amend"
RAW = ROOT / "outputs"
CONVERSIONS = ("uncorrected", "corrected")
SIGNALS = ("vix9d", "iv7")
MODELS = ("HAR", "XGBoost")
CUTS = ("_cuts5-50-95", "_cuts33-67", "_cuts10-30-70-90")
DELTA = 0.05


def tree(conversion):
    return AMEND if conversion == "corrected" else RAW


def regime_dir(conversion, arm):
    if arm == "daily_session":
        return tree(conversion) / "des"
    return tree(conversion) / "weekly/regimes" / arm


# ------------------------------------------------------------------------------------------- regime coverage
def top_cell(path):
    """The effect of removing the top band, scored on top-band test rows."""
    t = pd.read_csv(path)
    t = t[t.arm.str.startswith("remove above")]
    return t[t.test_stratum == t.arm.str.replace("remove ", "", regex=False)].iloc[0]


def regimes():
    arms = ["daily_session", "daily_total"] + sorted(p.name for p in (RAW / "weekly/regimes").iterdir()
                                                     if p.is_dir() and p.name.startswith("weekly_"))
    cells, gates = [], []
    for conversion in CONVERSIONS:
        for arm in arms:
            for model in MODELS:
                directory = regime_dir(conversion, arm)
                variants = {"all test rows": "", "in range": "_in-range", "excluding 2020": "_excluding_2020",
                            **{c[1:]: c for c in CUTS}}
                rows = {}
                for name, suffix in variants.items():
                    path = directory / f"effects_{model}{suffix}.csv"
                    if not path.exists():
                        raise FileNotFoundError(path)
                    c = top_cell(path)
                    rows[name] = c
                    cells.append({"conversion": conversion, "arm": arm, "model": model, "variant": name, "effect": c.effect,
                                  "null_q95": c.null_q95, "flag_cell": bool(c.important_cellwise),
                                  "flag_family": bool(c.important_familywise)})
                family = {k: bool(v.important_familywise) for k, v in rows.items()}
                status = ("Established" if all(family.values()) else "Fragile" if family["all test rows"] else "Inconclusive")
                gates.append({"conversion": conversion, "arm": arm, "model": model, "status": status,
                              "variants_flagged_family": sum(family.values()), "variants": len(family),
                              "failed_variants": "; ".join(k for k, v in family.items() if not v),
                              "effect": rows["all test rows"].effect, "null_q95": rows["all test rows"].null_q95})
    return {"regime_cells": pd.DataFrame(cells), "regime_gates": pd.DataFrame(gates)}


def rgm4():
    rows = []
    for conversion in CONVERSIONS:
        for model in MODELS:
            for suffix in ("", *CUTS):
                t = pd.read_csv(regime_dir(conversion, "daily_session") / f"attribution_{model}{suffix}.csv").set_index("method")
                f = t["fidelity_spearman"]
                rows.append({"conversion": conversion, "model": model, "cuts": suffix[5:] or "10-50-90", **f.to_dict(),
                             "best": ", ".join(f.index[np.isclose(f, f.max())])})
    table = pd.DataFrame(rows)
    verdicts = []
    for conversion, g in table.groupby("conversion", sort=False):
        winners = [m for m in ("LOO", "Shapley", "Banzhaf") if g.best.str.contains(m).all()]
        verdicts.append({"conversion": conversion, "claim": "No attribution method dominates (RGM4)",
                         "status": "Retained" if not winners else "Not retained", "detail": f"always best: {winners or 'none'}"})
    return {"rgm4_fidelity": table, "rgm4_gate": pd.DataFrame(verdicts)}


# ------------------------------------------------------------------------------------------- P4a and placebo
def regime_losses(conversion, variance, info, model):
    d = pd.read_csv(regime_dir(conversion, f"weekly_{variance}_S7_{info}") / f"test_losses_{model}.csv",
                    parse_dates=["origin_date", "target_date"]).set_index("origin_date")
    arm = [c for c in d if c.startswith("remove above")][0]
    top = d[d.test_band == d.test_band.max()]
    out = pd.DataFrame({"effect": top[arm] - top["full"], "year": top.target_date.dt.year, "full": top["full"]})
    if f"inrange {arm}" in top:
        out["inrange"] = top[f"inrange {arm}"].astype(bool)
    return out


def placebo_p4a():
    rows = []
    for variance in ("total", "session"):
        for model in MODELS:
            path = AMEND / "weekly/placebo" / f"regime_{variance}_{model}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            z = np.load(path)
            dates = pd.to_datetime(z["origin_date"])
            base = regime_losses("corrected", variance, "rv", model)
            if not dates.equals(pd.DatetimeIndex(base.index)) or not np.allclose(z["effect_rv"], base.effect, atol=1e-9):
                raise ValueError("Placebo run and regime game disagree on the past-volatility arm.")
            keep_year = base.year.to_numpy() != 2020
            for signal in SIGNALS:
                real = regime_losses("corrected", variance, signal, model)
                if not np.allclose(z[f"effect_{signal}"], real.effect, atol=1e-9):
                    raise ValueError("Placebo run and regime game disagree on the signal arm.")
                e_rv, e_s, e_p = z["effect_rv"], z[f"effect_{signal}"], z[f"placebo_{signal}"]
                masks = {"all test weeks": (np.ones(len(e_rv), bool), None),
                         "in range": (z["inrange_rv"] & z[f"inrange_{signal}"], z["inrange_rv"][None, :] & z[f"placebo_inrange_{signal}"]),
                         "excluding 2020": (keep_year, None)}
                for variant, (m, per_draw) in masks.items():
                    d_signal = float((e_rv - e_s)[m].mean())
                    if per_draw is None:
                        d_placebo = (e_rv[None, :] - e_p)[:, m].mean(axis=1)
                    else:
                        d_placebo = np.array([(e_rv - e_p[d])[per_draw[d]].mean() for d in range(len(e_p))])
                    gap = contrast((e_p.mean(axis=0) - e_s)[m])
                    rows.append({"variance": variance, "model": model, "signal": signal, "variant": variant, "weeks": int(m.sum()),
                                 "draws": len(e_p), "D_signal": d_signal, "D_placebo_mean": float(np.nanmean(d_placebo)),
                                 "D_placebo_p05": float(np.nanpercentile(d_placebo, 5)),
                                 "D_placebo_p95": float(np.nanpercentile(d_placebo, 95)),
                                 "p_rank": float((1 + np.sum(d_placebo >= d_signal)) / (1 + len(d_placebo))),
                                 "placebo_minus_signal": gap["estimate"], "lo": gap["lo"], "hi": gap["hi"]})
    t = pd.DataFrame(rows)
    t["p_gate"] = t.p_rank
    for (_, variant), g in t[(t.model == "HAR")].groupby(["variance", "variant"]):
        t.loc[g.index, "p_gate"] = holm(g.p_rank.to_numpy())
    return {"placebo_p4a": t}


def p4a_gate():
    placebo = placebo_p4a()["placebo_p4a"]
    rows = []
    for conversion in CONVERSIONS:
        tests = pd.read_csv(tree(conversion) / "weekly/analysis/p4a_regime.csv")
        for model in MODELS:
            for signal in SIGNALS:
                pick = lambda v: tests[(tests.variance == v) & (tests.model == model) & (tests.signal == signal)].iloc[0]
                total, session = pick("total"), pick("session")
                row = {"conversion": conversion, "model": model, "signal": signal, "E_rv": total.E_rv, "E_signal": total.E_signal,
                       "D": total.estimate, "lo": total.lo, "hi": total.hi, "p_holm": total.p_holm, "delta": total.delta,
                       "D_session": session.estimate, "a_baseline_flagged": bool(total.E_rv_flag_cell),
                       "b_holm": bool(total.p_holm < 0.05), "c_sign_session": bool(np.sign(session.estimate) == np.sign(total.estimate))}
                robust = True
                for variant, suffix in (("in range", "_in-range"), ("excluding 2020", "_excluding_2020")):
                    flag = bool(top_cell(regime_dir(conversion, "weekly_total_S7_rv") / f"effects_{model}{suffix}.csv").important_cellwise)
                    rv, s = (regime_losses(conversion, "total", i, model) for i in ("rv", signal))
                    if variant == "excluding 2020":
                        keep = rv.year != 2020
                    elif "inrange" in rv:
                        keep = rv.inrange & s.inrange
                    else:                       # the stored uncorrected losses carry no in-range flags
                        keep = None
                    c = contrast((rv.effect - s.effect)[keep]) if keep is not None else {"estimate": np.nan, "lo": np.nan, "hi": np.nan}
                    tag = variant.replace(" ", "_")
                    row.update({f"{tag}_baseline_flagged": flag, f"{tag}_D": c["estimate"], f"{tag}_lo": c["lo"], f"{tag}_hi": c["hi"]})
                    robust &= flag and c["lo"] > 0
                row["e_robust"] = bool(robust)
                if conversion == "corrected":
                    p = placebo[(placebo.variance == "total") & (placebo.model == model) & (placebo.signal == signal)
                                & (placebo.variant == "all test weeks")].iloc[0]
                    row.update(placebo_p=p.p_gate, d_placebo=bool(p.p_gate < 0.05))
                    core = row["a_baseline_flagged"] and row["b_holm"] and row["c_sign_session"] and row["d_placebo"]
                    null = -total.delta < total.lo and total.hi < total.delta
                    row["status"] = ("Established" if core and robust else "Fragile" if core else "Null" if null else "Inconclusive")
                else:
                    row["status"] = total.verdict
                rows.append(row)
    return {"p4a_gate": pd.DataFrame(rows)}


# ------------------------------------------------------------------------------------------- windows and selection
def verdict(lo, hi, delta):
    """lo, hi bound loss(alternative) - loss(expanding)."""
    if lo > 0:
        return "Established: expanding better"
    if hi < 0:
        return "Established: alternative better"
    return "Null" if -delta < lo and hi < delta else "Inconclusive"


def windows():
    rows = []
    for conversion in CONVERSIONS:
        base = tree(conversion) / "weekly/windows"
        pairs, levels = pd.read_csv(base / "pairwise.csv"), pd.read_csv(base / "policy_losses.csv").set_index(["tag", "policy"])
        for r in pairs.itertuples():
            expanding = levels.loc[(r.tag, "expanding"), "mean_qlike_common"]
            lo, hi, delta = -r.hi, -r.lo, DELTA * expanding
            rows.append({"conversion": conversion, "tag": r.tag, "policy": r.a, "loss_expanding": expanding,
                         "loss_policy": levels.loc[(r.tag, r.a), "mean_qlike_common"], "difference": -r.gain_of_a, "lo": lo, "hi": hi,
                         "delta": delta, "n": r.n, "in_mcs": bool(levels.loc[(r.tag, r.a), "in_mcs10"]),
                         "expanding_in_mcs": bool(levels.loc[(r.tag, "expanding"), "in_mcs10"]),
                         "status": "Identical to expanding" if lo == hi == 0 else verdict(lo, hi, delta)})
    return {"window_verdicts": pd.DataFrame(rows)}


def selection():
    rows, sim = [], []
    for conversion in CONVERSIONS:
        base = tree(conversion) / "hssr"
        losses = pd.read_csv(base / "final_policy_losses.csv").set_index("policy")["mean_qlike"]
        mcs = pd.read_csv(base / "final_mcs.csv").set_index("policy")["in_mcs"]
        pairs = pd.read_csv(base / "final_pairwise.csv")
        delta = DELTA * losses["expanding"]
        for r in pairs.itertuples():
            a, b = r.a_better_than_b.split(" vs ")
            if b != "expanding":
                continue
            lo, hi = -r.ci_hi, -r.ci_lo
            rows.append({"conversion": conversion, "policy": a, "loss_expanding": losses["expanding"], "loss_policy": losses[a],
                         "difference": -r.mean_diff, "lo": lo, "hi": hi, "delta": delta, "in_mcs": bool(mcs[a]),
                         "status": "Identical to expanding" if lo == hi == 0 else verdict(lo, hi, delta)})
        raw = pd.read_csv(base / "sim_raw.csv")
        raw = raw[(raw.validation == 250) & (raw.since_break > 250)]
        gain = (raw.loss_expanding - raw.loss_adaptive).groupby([raw.gap, raw.seed]).mean()
        for gap, g in gain.groupby(level=0):
            x, rng = g.to_numpy(), np.random.default_rng(0)
            boot = x[rng.integers(len(x), size=(4000, len(x)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            sim.append({"conversion": conversion, "gap": gap, "replications": len(x), "adaptive_gain": x.mean(), "lo": lo, "hi": hi})
    sim = pd.DataFrame(sim)
    gate = []
    for conversion, g in sim.groupby("conversion", sort=False):
        g = g.set_index("gap")
        ok = g.loc[1.0, "lo"] > 0 and not g.loc[0.0, "lo"] > 0
        gate.append({"conversion": conversion, "claim": "Selection pays only after a large break (SEL6)",
                     "status": "Established in one simulated process" if ok else "Not retained",
                     "detail": f"gain full break {g.loc[1.0, 'adaptive_gain']:.4f}, no break {g.loc[0.0, 'adaptive_gain']:.4f}"})
    return {"selection_verdicts": pd.DataFrame(rows), "selection_sim": sim, "selection_sim_gate": pd.DataFrame(gate)}


def registered_contrasts():
    out = {}
    for name in ("p1_substitution", "p2_advantage_tests", "p3_old_crises"):
        parts = []
        for conversion in CONVERSIONS:
            t = pd.read_csv(tree(conversion) / f"weekly/analysis/{name}.csv")
            parts.append(t[t.variance == "total"].assign(conversion=conversion))
        t = pd.concat(parts)
        if name == "p1_substitution":
            ph = pd.read_csv(AMEND / "weekly/analysis/posthoc_p1_har.csv")
            ph = ph[(ph.variance == "total") & (~ph.smeared)]
            fragile = []
            for r in t.itertuples():
                if r.conversion != "corrected" or r.verdict != "established":
                    fragile.append(r.verdict)
                    continue
                check = ph[(ph.signal == r.signal) & (ph.window == r.window)]
                if r.model != "HAR" or check.empty:
                    raise ValueError("A newly established XGBoost P1 result needs its fragility checks computed.")
                f = pd.read_csv(AMEND / "summary/p1_fragility.csv")
                f = f[(f.signal == r.signal) & (f.window == r.window)]
                fragile.append("Fragile" if ((f.lo <= 0) & (f.hi >= 0)).any() else "established")
            t["status"] = fragile
        out[name] = t
    return out


# ------------------------------------------------------------------------------------------- attribution
def block_arms(conversion):
    """arm-model pairs of the block experiment: (label, directory holding the analysed tables, primary)."""
    out = []
    session = tree(conversion) / "exp_analysis"
    for tag, model in (("har", "HAR"), ("xgb", "XGBoost")):
        out.append(("daily_session", model, session / tag, True))
    weekly = tree(conversion) / "weekly/blocks_analysis"
    for path in sorted((RAW / "weekly/blocks_analysis").iterdir()):
        if path.is_dir():
            name = path.name
            model = "XGBoost" if "_XGBoost" in name else "HAR"
            out.append((name.replace("_XGBoost", "").replace("_HAR", ""), model, weekly / name, not name.endswith("_w13")))
    return out


def series_ci(x, draws=4000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    idx = stationary_bootstrap_indices(len(x), default_block_length(len(x)), np.random.default_rng(seed), draws)
    return float(x.mean()), *(float(v) for v in np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def transfer():
    rows = []
    for conversion in CONVERSIONS:
        for arm, model, directory, primary in block_arms(conversion):
            f = pd.read_csv(directory / "fidelity.csv")
            f = f[(f.values_window == 0) & f.method.isin(["LOO", "Shapley", "Banzhaf"])]
            for (method, kind), g in f.groupby(["method", "kind"]):
                same = g[g.window == 0].groupby("index").rho.mean()
                later = g[g.window >= 1].groupby("index").rho.mean()
                gap = (same - later).dropna().sort_index()
                estimate, lo, hi = series_ci(gap)
                rows.append({"conversion": conversion, "arm": arm, "model": model, "primary": primary, "method": method, "kind": kind,
                             "same_window": g[g.window == 0].rho.mean(), "next_windows": g[g.window >= 1].rho.mean(),
                             "gap": estimate, "gap_lo": lo, "gap_hi": hi,
                             "holds": bool(g[g.window >= 1].rho.mean() < 0.2 and lo > 0)})
    t = pd.DataFrame(rows)
    gate = []
    for conversion, g in t[t.primary].groupby("conversion", sort=False):
        pairs = g.groupby(["arm", "model"]).holds.all()
        share = pairs.mean()
        gate.append({"conversion": conversion, "claim": "Block values carry little to later windows (SPY2, REG-H3, WKL9)",
                     "status": "Established" if share == 1 else "Fragile" if share >= 0.5 else "Withdrawn",
                     "detail": f"{int(pairs.sum())} of {len(pairs)} primary arm-model pairs; largest next-window mean "
                               f"{g.next_windows.max():.3f}"})
    return {"transfer_cells": t, "transfer_gate": pd.DataFrame(gate)}


def holm_tables(conversion):
    session = pd.read_csv(tree(conversion) / "exp_analysis/primary_holm.csv").assign(stem="daily_session")
    weekly = pd.read_csv(tree(conversion) / "weekly/blocks_analysis/all_primary_holm.csv")
    return pd.concat([session, weekly], ignore_index=True)


def h1_h4():
    h1, h4 = [], []
    for conversion in CONVERSIONS:
        table = holm_tables(conversion)
        for r in table[(table.hyp == "H1")].itertuples():
            h1.append({"conversion": conversion, "arm": r.stem, "model": r.model, "estimate": r.est, "lo": r.lo, "hi": r.hi,
                       "p_holm": r.p_holm, "supports": bool(r.est < 0 and r.p_holm < 0.05)})
        for arm, model, directory, primary in block_arms(conversion):
            d = pd.read_csv(directory / "h4.csv")
            for r in d.itertuples():
                m = table[(table.hyp == "H4") & (table.stem == (arm if arm != "daily_session" else "daily_session"))
                          & (table.model == model) & table.contrast.str.endswith(r.method)]
                if len(m) != 1:
                    raise ValueError(f"H4 Holm row not found for {conversion} {arm} {model} {r.method}")
                p = float(m.p_holm.iloc[0])
                supported = r.beta > 0 and p < 0.05 and r.oos_gain > 0 and r.oos_lo > 0
                h4.append({"conversion": conversion, "arm": arm, "model": model, "primary": primary, "method": r.method,
                           "beta": r.beta, "lo": r.beta_lo, "hi": r.beta_hi, "p_holm": p, "oos_gain": r.oos_gain,
                           "oos_lo": r.oos_lo, "oos_hi": r.oos_hi,
                           "status": "Supported" if supported else "Null" if r.oos_hi < 0.01 else "Inconclusive"})
    h1, h4 = pd.DataFrame(h1), pd.DataFrame(h4)
    gate = []
    for conversion in CONVERSIONS:
        trees = h1[(h1.conversion == conversion) & (h1.model == "XGBoost") & ~h1.arm.str.endswith("_w13")]
        share = trees.supports.mean()
        gate.append({"conversion": conversion, "claim": "Banzhaf more reproducible than Shapley for trees (REG-H1, WKL9)",
                     "status": "Established" if share == 1 else "Fragile" if share >= 0.5 else "Inconclusive",
                     "detail": f"{int(trees.supports.sum())} of {len(trees)} primary XGBoost arms"})
        cells = h4[(h4.conversion == conversion) & h4.primary]
        counts = cells.status.value_counts()
        gate.append({"conversion": conversion, "claim": "Block values do not track state similarity (REG-H4)",
                     "status": "Null in most arms" if counts.get("Null", 0) > len(cells) / 2 else "Label not retained",
                     "detail": ", ".join(f"{k} {v}" for k, v in counts.items()) + f" of {len(cells)} primary cells"})
    return {"h1_cells": h1, "h4_cells": h4, "h1_h4_gate": pd.DataFrame(gate)}


def sim1():
    rows = []
    for conversion in CONVERSIONS:
        for tag, model in (("har_v3", "HAR"), ("xgboost_v3", "XGBoost")):
            t = pd.read_csv(tree(conversion) / f"layer_b/{tag}/paired_summary.csv")
            for r in t[(t.gap > 0) & (t.episodes >= 4)].itertuples():
                rows.append({"conversion": conversion, "model": model, "gap": r.gap, "episodes": r.episodes, "forward": r.forward,
                             "recovered_LOO": r.stress_ratio_loo, "recovered_Shapley": r.stress_ratio_shapley,
                             "recovered_Banzhaf": r.stress_ratio_banzhaf, "holds": bool(r.stress_ratio_shapley > r.stress_ratio_loo)})
    t = pd.DataFrame(rows)
    gate = []
    for conversion, g in t.groupby("conversion", sort=False):
        share = g.holds.mean()
        gate.append({"conversion": conversion, "claim": "LOO under-credits repeated stress episodes, Shapley less (SIM1)",
                     "status": "Established (simulation)" if share == 1 else "Fragile" if share > 0.5 else "Withdrawn",
                     "detail": f"{int(g.holds.sum())} of {len(g)} cells"})
    return {"sim1_cells": t, "sim1_gate": pd.DataFrame(gate)}


def spy3():
    rows = []
    for conversion in CONVERSIONS:
        for tag in ("har", "xgboost", "xgboost_rich", "nn", "nn_rich"):
            v = pd.read_csv(tree(conversion) / f"layer_c/{tag}/block_values.csv")
            wide = v[v.method.isin(["LOO", "Shapley"])].pivot(index=["origin_target_date", "block_id"], columns="method", values="value")
            per = wide.groupby(level=0).apply(lambda g: spearmanr(g.LOO, g.Shapley).statistic)
            stable = stability(v[v.method.isin(["LOO", "Shapley"])])      # the record's own definition
            rows.append({"conversion": conversion, "run": tag, "origins": len(per), "median_agreement": per.median(),
                         "q25": per.quantile(0.25), "q75": per.quantile(0.75), "mean_stability_LOO": stable["LOO"],
                         "mean_stability_Shapley": stable["Shapley"]})
    t = pd.DataFrame(rows)
    gate = []
    for conversion, g in t.groupby("conversion", sort=False):
        g = g.set_index("run").median_agreement
        flexible = g.drop("har")
        ok = g["har"] >= 0.8 and (flexible <= 0.6).all()
        gate.append({"conversion": conversion, "claim": "Methods agree for HAR and diverge for flexible models (SPY3)",
                     "status": "Retained" if ok else "Not retained",
                     "detail": f"HAR {g['har']:.2f}; flexible {flexible.min():.2f} to {flexible.max():.2f}"})
    return {"spy3_agreement": t, "spy3_gate": pd.DataFrame(gate)}


def oracle():
    gate = []
    for conversion in CONVERSIONS:
        c = pd.read_csv(tree(conversion) / "oracle_analysis/har_comparisons.csv")
        c = c[(c.gap == 0) & (c.method == "Shapley")].set_index("comparison")
        orc = c.loc["1 oracle: disattenuated rho(window1,window2)"]
        diff = c.loc["1 realized minus oracle"]
        real = c.loc["1 single window: disattenuated rho(window1,window2), realized"]
        v = pd.read_csv(tree(conversion) / "section11_analysis/vardecomp.csv")
        share = v[v.method.isin(["Shapley", "Banzhaf"])].cross_cov_share
        limited = orc.lo > 0.8 and diff.hi < 0
        gate.append({"conversion": conversion, "claim": "Shared evaluation noise explains much of the instability (ORC1, ORC4)",
                     "status": "Established in one process family" if limited and (share > 0.5).all() else "Not retained",
                     "detail": f"stationary HAR Shapley realized {real.est:.2f}, oracle {orc.est:.2f} [{orc.lo:.2f}, {orc.hi:.2f}]; "
                               f"cross-coalition share {share.min():.3f} to {share.max():.3f}"})
    return {"oracle_gate": pd.DataFrame(gate)}


# ------------------------------------------------------------------------------------------- P4b, P4c and placebo
def credit(values, state):
    high = state >= np.quantile(state, 0.90)
    total = np.abs(values).sum()
    return float(values[high].sum() / total) if total > 0 else np.nan


def block_placebo():
    rows = []
    tests = pd.read_csv(AMEND / "weekly/analysis/p4b_block_credit.csv")
    agree = pd.read_csv(AMEND / "weekly/analysis/p4c_agreement.csv")
    for variance in ("total", "session"):
        files = sorted((AMEND / "weekly/placebo/blocks" / variance).glob("origin_*.npz"))
        base_dir = AMEND / "weekly/blocks" / f"weekly_{variance}_S7_rv_HAR"
        base = {json.loads(str(load(p)["meta"]))["origin"]: p for p in sorted(base_dir.glob("origin_*.npz"))}
        if not files or len(files) != len(base):
            raise FileNotFoundError(f"block placebo for {variance}: {len(files)} of {len(base)} origins")
        per = {s: [] for s in SIGNALS}
        for path in files:
            z = load(path)
            o = load(base[json.loads(str(z["meta"]))["origin"]])
            if not np.array_equal(o["block_id"], z["block_id"]):
                raise ValueError("Placebo and main run have different blocks.")
            a, b = shapley(o, 0, "A"), shapley(o, 0, "B")
            base_credit = credit((a + b) / 2, o["block_mean_log_rv"])
            for s in SIGNALS:
                pa, pb = z[f"A_{s}"], z[f"B_{s}"]
                per[s].append({"difference": [base_credit - credit((pa[d] + pb[d]) / 2, z["block_mean_log_rv"]) for d in range(len(pa))],
                               "cross": [np.nanmean([rho(a, pb[d]), rho(b, pa[d])]) for d in range(len(pa))],
                               "r1": [rho(pa[d], pb[d]) for d in range(len(pa))], "r0": rho(a, b)})
        for s in SIGNALS:
            difference = np.nanmean(np.array([p["difference"] for p in per[s]]), axis=0)
            cross = np.nanmean(np.array([p["cross"] for p in per[s]]), axis=0)
            r1 = np.nanmean(np.array([p["r1"] for p in per[s]]), axis=0)
            r0 = np.nanmean([p["r0"] for p in per[s]])
            adjusted = cross / np.sqrt(r0 * r1)
            t = tests[(tests.variance == variance) & (tests.model == "HAR") & (tests.signal == s) & (tests.method == "Shapley")].iloc[0]
            a = agree[(agree.variance == variance) & (agree.model == "HAR") & (agree.signal == s)].iloc[0]
            rows.append({"variance": variance, "signal": s, "draws": len(difference), "p4b_signal": t.estimate,
                         "p4b_placebo_min": difference.min(), "p4b_placebo_max": difference.max(),
                         "p4b_outside_placebo": bool(t.estimate > difference.max() or t.estimate < difference.min()),
                         "p4b_registered_verdict": t.verdict if variance == "total" else "",
                         "p4c_signal": a.disattenuated, "p4c_placebo_min": adjusted.min(), "p4c_placebo_max": adjusted.max(),
                         "p4c_reorders_more_than_placebo": bool(a.disattenuated < adjusted.min())})
    return {"placebo_blocks": pd.DataFrame(rows)}


def p1_fragility():
    """The two checks of the amended ROB1 rule, with intervals, for every corrected P1 cell."""
    from scripts.analyse_weekly import aligned, forecasts
    base = AMEND / "weekly"
    rows = []
    for model in MODELS:
        rv = forecasts("total", "S7", "rv", model, base)
        for signal in SIGNALS:
            s = forecasts("total", "S7", signal, model, base)
            for w in (52, 104, 208):
                d = aligned((rv[f"loss_roll{w}"] - rv["loss_expanding"]).rename("a"),
                            (s[f"loss_roll{w}"] - s["loss_expanding"]).rename("b"))
                x = d.a - d.b
                top = x.abs().sort_values(ascending=False).head(13).index
                for check, series in (("excluding 2020", x[x.index.year != 2020]), ("without 13 largest weeks", x.drop(top))):
                    rows.append({"model": model, "signal": signal, "window": w, "check": check, **contrast(series)})
    return {"p1_fragility": pd.DataFrame(rows)}


PARTS = (regimes, rgm4, placebo_p4a, p4a_gate, windows, selection, p1_fragility, registered_contrasts, transfer, h1_h4,
         sim1, spy3, oracle, block_placebo)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    skipped, gates = [], []
    for part in PARTS:
        try:
            tables = part()
        except FileNotFoundError as error:
            skipped.append(f"{part.__name__}: {error}")
            continue
        for name, table in tables.items():
            table.to_csv(OUT / f"{name}.csv", index=False)
            if name.endswith("_gate") and "claim" in table:
                gates.append(table)
        print(f"{part.__name__}: wrote {', '.join(tables)}")
    if gates:
        pd.concat(gates).to_csv(OUT / "claim_gates.csv", index=False)
    if skipped:
        print("\nskipped (inputs missing):\n  " + "\n  ".join(skipped))


if __name__ == "__main__":
    main()
