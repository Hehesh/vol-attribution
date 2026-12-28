"""HSSR evaluation.

Stage `dev`   : tune the two development-period choices (best static rule, conservative threshold tau). Target dates < 2017-01-01.
Stage `final` : run the frozen specification on target dates from 2017-01-01. Run once after the spec is committed.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json
import numpy as np, pandas as pd
from arch.bootstrap import MCS, StationaryBootstrap, optimal_block_length
from src.forecasting import load_forecasting_data, losses
from src.sample_rules import (FINAL_TEST_START, RULES, RULES_EXT, add_conservative, add_policies, dm_test,
                              rule_forecasts, sign_agreement, switching_rate, use_corrected)

TAUS = (0.0, 1.0, 2.0, 3.0)
V_MAIN, V_SENS = 250, (125, 500)
pd.set_option("display.width", 220)


SMEAR = False          # set by --smear: corrected forecasts in validation and evaluation alike
_FORECASTS = {}


def prepare(rules, validation):
    key = (tuple(rules), SMEAR)
    if key not in _FORECASTS:
        fc = rule_forecasts(load_forecasting_data(), rules, smearing=SMEAR)
        _FORECASTS[key] = use_corrected(fc, rules) if SMEAR else fc
    return add_policies(_FORECASTS[key], rules, validation)


def stat_block(x):
    return float(max(2.0, optimal_block_length(pd.Series(x))["stationary"].iloc[0]))


def boot_ci(d, draws=2000, seed=0, block=None):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    b = block or stat_block(d)
    bs = StationaryBootstrap(b, d, seed=seed)
    means = np.array([m[0][0].mean() for m in bs.bootstrap(draws)])
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), b


def dev_stage(out):
    fc = prepare(RULES, V_MAIN)
    dev = fc[fc.target_date < FINAL_TEST_START].dropna(subset=["adaptive"])
    static = {r: dev[f"loss_{r}"].mean() for r in RULES}
    best_static = min(static, key=static.get)
    cons = {}
    for tau in TAUS:
        c = add_conservative(fc, RULES, V_MAIN, tau)
        cc = c[c.target_date < FINAL_TEST_START].dropna(subset=["conservative"])
        cons[tau] = float(cc["loss_conservative"].mean())
    tau_star = min(cons, key=cons.get)
    spec = {"best_static_dev": best_static, "dev_static_losses": static, "tau_star": tau_star, "dev_conservative_losses": {str(k): v for k, v in cons.items()},
            "dev_origins": int(len(dev)), "first_selection_origin": str(dev.origin_date.min().date())}
    (out / "dev_tuning.json").write_text(json.dumps(spec, indent=2, default=str))
    print(json.dumps(spec, indent=2, default=str))


def policy_losses(fc, v, tau, best_static, rules):
    c = add_conservative(fc, rules, v, tau)
    c["loss_static_dev_best"] = c[f"loss_{best_static}"]
    return c


def final_stage(out, extended=False):
    spec = json.loads((out / "dev_tuning.json").read_text())
    best_static, tau = spec["best_static_dev"], spec["tau_star"]
    rules = RULES_EXT if extended else RULES
    sfx = "_ext" if extended else ""
    fc = prepare(rules, V_MAIN)
    fc = policy_losses(fc, V_MAIN, tau, best_static, rules)
    test = fc[fc.target_date >= FINAL_TEST_START].dropna(subset=["adaptive", "conservative"]).reset_index(drop=True)
    print(f"final origins {test.origin_date.min().date()} to {test.origin_date.max().date()}: {len(test)}; best static (dev) {best_static}, tau* {tau}")
    pol = [*rules, "static_dev_best", "combination", "adaptive", "conservative"]
    tab = pd.DataFrame({"policy": pol, "mean_qlike": [test[f"loss_{p}"].mean() for p in pol]})
    # variance-scale MSE as a secondary check (dominated by spikes)
    fvar = {p: (test[p] if p in rules or p in ("combination", "adaptive", "conservative") else test[best_static]) for p in pol}
    tab["mse_variance_x1e8"] = [float(np.mean((test["actual"] - fvar[p]) ** 2) * 1e8) for p in pol]
    tab.to_csv(out / f"final_policy_losses{sfx}.csv", index=False)
    print("\nFinal-period mean QLIKE and variance-scale MSE\n", tab.round(4).to_string(index=False))

    pairs = []
    for a, b in [("adaptive", "expanding"), ("adaptive", "roll500"), ("adaptive", "combination"), ("adaptive", "static_dev_best"),
                 ("conservative", "expanding"), ("conservative", "adaptive"), ("combination", "expanding"), ("combination", "roll500"),
                 ("roll500", "expanding"), ("roll250", "roll1000")]:
        d = (test[f"loss_{b}"] - test[f"loss_{a}"]).to_numpy()
        m, lo, hi, blk = boot_ci(d)
        m2, lo2, hi2, _ = boot_ci(d, block=max(2.0, round(len(d) ** (1 / 3))))
        t, p = dm_test(d)
        ex = test[test.target_date.dt.year != 2020]
        d_ex = (ex[f"loss_{b}"] - ex[f"loss_{a}"]).to_numpy()
        pairs.append({"a_better_than_b": f"{a} vs {b}", "mean_diff": m, "ci_lo": lo, "ci_hi": hi, "pw_block": blk, "ci_lo_n13": lo2, "ci_hi_n13": hi2,
                      "dm_hln_stat": t, "dm_hln_p": p, "mean_diff_ex2020": float(d_ex.mean())})
    pairs = pd.DataFrame(pairs); pairs.to_csv(out / f"final_pairwise{sfx}.csv", index=False)
    print("\nPaired QLIKE differences (positive favors the first policy)\n", pairs.round(4).to_string(index=False))

    L = pd.DataFrame({p: test[f"loss_{p}"] for p in pol})
    dup = {c: next(k for k in L.columns if np.array_equal(L[k].to_numpy(), L[c].to_numpy())) for c in L.columns}   # identical series
    Lu = L[[c for c in L.columns if dup[c] == c]]                  # MCS is degenerate with duplicate series; keep one representative
    blk = int(round(np.median([stat_block(Lu[c].to_numpy()) for c in Lu.columns])))
    mcs = MCS(Lu, size=0.10, reps=1000, block_size=max(blk, 2), method="R", seed=0); mcs.compute()
    inc = set(mcs.included)
    in_mcs = [dup[p] in inc for p in pol]
    print(f"\nModel confidence set (10%, block {blk}), identical series share the representative's status: {[p for p, f in zip(pol, in_mcs) if f]}")
    pd.DataFrame({"policy": pol, "representative": [dup[p] for p in pol], "in_mcs": in_mcs}).to_csv(out / f"final_mcs{sfx}.csv", index=False)

    print(f"\nSwitching rate adaptive {switching_rate(fc.loc[fc.target_date >= FINAL_TEST_START, 'selected']):.3f}; shares:",
          test["selected"].value_counts(normalize=True).round(3).to_dict())
    # does a switch improve later loss? next-22-origin loss of the new rule minus the old one
    sel = fc["selected"]; sw = fc.index[(sel != sel.shift()) & sel.shift().notna() & (fc.target_date >= FINAL_TEST_START)]
    gains = []
    for i in sw:
        if i + 22 < len(fc):
            gains.append(fc.loc[i:i + 21, f"loss_{sel.shift()[i]}"].mean() - fc.loc[i:i + 21, f"loss_{sel[i]}"].mean())
    print(f"switch events {len(gains)}; mean next-22 gain from switching {np.mean(gains):.4f}; share positive {np.mean(np.array(gains) > 0):.2f}" if gains else "no switches")
    json.dump({"switch_events": len(gains), "mean_gain": float(np.mean(gains)) if gains else None, "share_positive": float(np.mean(np.array(gains) > 0)) if gains else None},
              open(out / f"final_switches{sfx}.json", "w"))

    # H1 reliability: final, and pooled over all feasible origins (development included; descriptive)
    rel = []
    for scope, frame in [("final only", fc[fc.target_date >= FINAL_TEST_START]), ("all feasible origins", fc)]:
        for a, b in [("roll250", "roll1000"), ("roll500", "expanding"), ("roll250", "expanding")]:
            diff = (frame[f"loss_{b}"] - frame[f"loss_{a}"]).to_numpy()
            for stride, lab in [(2 * V_MAIN, "non-overlapping"), (22, "stride 22 (overlapping)")]:
                r = sign_agreement(diff, V_MAIN, V_MAIN, stride)
                rel.append({"scope": scope, "pair": f"{a} vs {b}", "blocks": lab, **r})
    rel = pd.DataFrame(rel); rel.to_csv(out / f"final_reliability{sfx}.csv", index=False)
    print("\nH1 sign agreement of trailing advantage with the next-250 advantage\n", rel.round(3).to_string(index=False))

    # H3: past-only state (tercile of trailing 22-day log RV against the expanding history of the same series)
    data = load_forecasting_data(); lr22 = data.set_index("date")["log_rv_22"]
    st = lr22.reindex(fc.origin_date).to_numpy()
    q33 = pd.Series(st).expanding(250).quantile(1 / 3).shift(1).to_numpy(); q67 = pd.Series(st).expanding(250).quantile(2 / 3).shift(1).to_numpy()
    fc["state"] = np.where(np.isnan(q33), None, np.where(st <= q33, "low", np.where(st >= q67, "high", "mid")))
    tt = fc[(fc.target_date >= FINAL_TEST_START)].dropna(subset=["adaptive", "conservative"])
    rows = []
    for s in ("low", "mid", "high"):
        d = (tt[tt.state == s]["loss_expanding"] - tt[tt.state == s]["loss_adaptive"]).to_numpy()
        if len(d) > 20:
            m, lo, hi, _ = boot_ci(d); rows.append({"state": s, "n": len(d), "adaptive_gain_vs_expanding": m, "ci_lo": lo, "ci_hi": hi})
    st_tab = pd.DataFrame(rows); st_tab.to_csv(out / f"final_state{sfx}.csv", index=False)
    print("\nH3 adaptive gain over expanding by past-only volatility state\n", st_tab.round(4).to_string(index=False))

    # regret diagnostics (descriptive upper bound): hindsight-best rule per next-250 block
    blocks = []
    for s in range(0, len(test) - 250 + 1, 250):
        blk_ = test.iloc[s:s + 250]
        means = {r: blk_[f"loss_{r}"].mean() for r in rules}
        blocks.append({"block_start": str(blk_.origin_date.iloc[0].date()), "hindsight_best": min(means, key=means.get),
                       "hindsight_loss": min(means.values()), "adaptive": blk_["loss_adaptive"].mean(), "expanding": means["expanding"], "roll500": means["roll500"]})
    pd.DataFrame(blocks).to_csv(out / f"final_hindsight{sfx}.csv", index=False)
    print("\nHindsight-best rule per 250-origin block (infeasible benchmark)\n", pd.DataFrame(blocks).round(4).to_string(index=False))

    if not extended:
        sens = []
        for v in V_SENS:
            f2 = policy_losses(prepare(rules, v), v, tau, best_static, rules)
            t2 = f2[f2.target_date >= FINAL_TEST_START].dropna(subset=["adaptive", "conservative"])
            for b in ("expanding", "roll500", "combination"):
                d = (t2[f"loss_{b}"] - t2["loss_adaptive"]).to_numpy(); m, lo, hi, _ = boot_ci(d)
                sens.append({"validation": v, "adaptive_vs": b, "mean_diff": m, "ci_lo": lo, "ci_hi": hi, "origins": len(t2)})
        sens = pd.DataFrame(sens); sens.to_csv(out / "final_validation_sensitivity.csv", index=False)
        print("\nSensitivity to the validation length\n", sens.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "final", "final_ext"])
    ap.add_argument("--out", default="outputs/hssr")
    ap.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    a = ap.parse_args()
    global SMEAR
    SMEAR = a.smear
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    {"dev": lambda: dev_stage(out), "final": lambda: final_stage(out), "final_ext": lambda: final_stage(out, extended=True)}[a.stage]()


if __name__ == "__main__":
    main()
