"""Regime-trimming game on SPY - effects, calibrated labels, attribution, desiderata checks.

Run after `run_null_calibration.py` has produced thresholds for the same model/variant.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from itertools import combinations
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from src.games import exact_banzhaf, exact_shapley, loo_values
from src.regime_cli import add_arm_arguments, build_game, model_tag
from src.regime_null import decide
from src.stats import stationary_bootstrap_indices



def load_thr(path):
    z = np.load(path, allow_pickle=True)
    return [{"mean": z[f"mean_{k}"], "sd": z[f"sd_{k}"], "cell_q": z[f"cell_q_{k}"], "maxt_q": float(z[f"maxt_{k}"])} for k in ("har", "xgb")], z


def effect_table(game, thr, z, **kw):
    STRATUM_NAMES = ["all", *game.band_names]
    E = game.effect_vector(**kw)
    cell, fam = decide(E, thr)
    cell_q = np.nanmax(np.stack([t["cell_q"] for t in thr]), axis=0)
    rows = []
    for i, arm in enumerate(game.arm_names()):
        for j, st in enumerate(STRATUM_NAMES):
            rows.append({"arm": arm, "test_stratum": st, "effect": E[i, j], "null_q95": cell_q[i, j],
                         "null_mean_har": thr[0]["mean"][i, j], "null_mean_xgb": thr[1]["mean"][i, j],
                         "important_cellwise": bool(cell[i, j]), "important_familywise": bool(fam[i, j])})
    return pd.DataFrame(rows), E


def interaction_table(game, E, z):
    STRATUM_NAMES = ["all", *game.band_names]
    arms = game.arm_names()
    b = arms.index("remove both tails (<p10 and >p90)")
    I = E[b] - E[0] - E[game.n_players - 1]
    rows = []
    for j, st in enumerate(STRATUM_NAMES):
        lo = min(z["inter_lo_har"][j], z["inter_lo_xgb"][j]); hi = max(z["inter_hi_har"][j], z["inter_hi_xgb"][j])
        rows.append({"test_stratum": st, "interaction": I[j], "null_lo": lo, "null_hi": hi, "outside_null": bool(I[j] < lo or I[j] > hi)})
    return pd.DataFrame(rows)


def attribution(game, sel):
    v = game.value_fn()
    full = game.full_mask
    daily = {m: game.daily_loss(m) for m in range(full + 1)}
    def val(m, idx=None):
        d = daily[m]; return -float((d[sel] if idx is None else d[idx]).mean())
    vals = {"LOO": loo_values(val, game.n_players), "Shapley": exact_shapley(val, game.n_players), "Banzhaf": exact_banzhaf(val, game.n_players)}
    removal = [sum(1 << i for i in c) for r in range(1, game.n_players + 1) for c in combinations(range(game.n_players), r)]
    actual = np.array([val(full) - val(full & ~g) for g in removal])
    out, fid = [], {}
    for name, a in vals.items():
        pred = np.array([sum(a[i] for i in range(game.n_players) if (g >> i) & 1) for g in removal])
        fid[name] = float(spearmanr(pred, actual).statistic)
        out.append({"method": name, **{game.band_names[i]: a[i] for i in range(game.n_players)}, "sum": a.sum(),
                    "v(N)-v(empty)": val(full) - val(0), "fidelity_spearman": fid[name]})
    return pd.DataFrame(out), vals, daily, removal


def bootstrap_values(game, daily, sel_idx, draws=1000, seed=0):
    n = len(sel_idx)
    idx = stationary_bootstrap_indices(n, max(2, round(n ** (1 / 3))), np.random.default_rng(seed), draws)
    point = {m: -daily[m][sel_idx].mean() for m in daily}
    base = {"LOO": loo_values(lambda m: point[m], game.n_players), "Shapley": exact_shapley(lambda m: point[m], game.n_players),
            "Banzhaf": exact_banzhaf(lambda m: point[m], game.n_players)}
    boots = {k: [] for k in base}
    for b in range(draws):
        v = {m: -daily[m][sel_idx][idx[b]].mean() for m in daily}
        boots["LOO"].append(loo_values(lambda m: v[m], game.n_players))
        boots["Shapley"].append(exact_shapley(lambda m: v[m], game.n_players))
        boots["Banzhaf"].append(exact_banzhaf(lambda m: v[m], game.n_players))
    rows = []
    for k, arr in boots.items():
        arr = np.array(arr)
        top = int(np.argmax(base[k]))
        rows.append({"method": k, "bootstrap_sd_mean": float(arr.std(axis=0).mean()), "bootstrap_sd_over_mean_abs_value": float(arr.std(axis=0).mean() / np.abs(base[k]).mean()),
                     "share_draws_same_top_band": float((arr.argmax(axis=1) == top).mean()),
                     "share_draws_same_ranking": float(np.mean([(np.argsort(a) == np.argsort(base[k])).all() for a in arr]))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    add_arm_arguments(ap)
    ap.add_argument("--out", default="outputs/des")
    ap.add_argument("--random-draws", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    game = build_game(args)
    m = model_tag(args)
    print(f"{m}: train rows {len(game.train)}, test days {len(game.test)}; cuts {np.round(game.cuts, 2)}")

    thr, z = load_thr(out / f"null_thresholds_{m}.npz")
    tab, E = effect_table(game, thr, z)
    tab.to_csv(out / f"effects_{m}.csv", index=False)
    inter = interaction_table(game, E, z); inter.to_csv(out / f"interaction_{m}.csv", index=False)
    for variant, kw, fn in [("in-range", {"in_range": True}, f"null_thresholds_{m}_inrange.npz"),
                            ("excluding 2020", {"exclude_years": (2020,)}, f"null_thresholds_{m}_ex2020.npz")]:
        if (out / fn).exists():
            t2, z2 = load_thr(out / fn)
            tv, _ = effect_table(game, t2, z2, **kw); tv.to_csv(out / f"effects_{m}_{variant.replace(' ', '_')}.csv", index=False)
            print(f"\n[{variant}] cells flagged cell-wise {int(tv.important_cellwise.sum())}, family-wise {int(tv.important_familywise.sum())}")
    pd.set_option("display.width", 200)
    print("\nEffects (mean QLIKE increase when an arm's rows are removed) with calibrated flags")
    print(tab.pivot(index="arm", columns="test_stratum", values="effect").round(4).to_string())
    print("\nFlags (cell-wise / family-wise):")
    flagged = tab[tab.important_cellwise | tab.important_familywise][["arm", "test_stratum", "effect", "null_q95", "important_cellwise", "important_familywise"]]
    print(flagged.round(4).to_string(index=False) if len(flagged) else "none")
    print("\nAdditivity of the two tails (interaction vs null 95% interval)\n", inter.round(4).to_string(index=False))

    # size-matched random deletion (descriptive, secondary control)
    rows = []
    keep = game.arm_keep_rows(); full = game.daily_loss(game.full_mask)
    per_row = pd.DataFrame({"origin_date": game.test["feature_date"], "target_date": game.test["target_date"],
                            "test_band": game.test_band, "full": full})
    for arm, k in keep.items():
        per_row[arm] = game.daily_loss_rows(k, key=("arm", arm))
        per_row[f"inrange {arm}"] = game.in_range_selector(k)
    per_row.to_csv(out / f"test_losses_{m}.csv", index=False)
    for arm, k in keep.items():
        n_remove = int((~k).sum())
        rand = game.size_matched_losses(n_remove, args.random_draws, seed=7)
        rows.append({"arm": arm, "rows_removed": n_remove, "effect_all": float((game.daily_loss_rows(k, key=('arm', arm)) - full).mean()),
                     "random_p50": float(np.median(rand.mean(axis=1) - full.mean())), "random_p95": float(np.percentile(rand.mean(axis=1) - full.mean(), 95))})
    sm = pd.DataFrame(rows); sm.to_csv(out / f"size_matched_{m}.csv", index=False)
    print("\nSize-matched random deletion (all test days)\n", sm.round(4).to_string(index=False))

    # attribution on the 4-band game and desiderata
    sel_all = game.test_selector()
    att, vals, daily, removal = attribution(game, sel_all)
    att.to_csv(out / f"attribution_{m}.csv", index=False)
    print("\nBand values (utility = minus mean QLIKE; positive = the band helps) and fidelity over all 15 removal sets\n", att.round(4).to_string(index=False))
    boot = bootstrap_values(game, daily, np.flatnonzero(sel_all)); boot.to_csv(out / f"bootstrap_{m}.csv", index=False)
    print("\nEvaluation-noise robustness of the values (stationary bootstrap over test days)\n", boot.round(3).to_string(index=False))

    # D9: values from the first half of the test span against removal effects in the second half
    half = len(game.test) // 2
    first = np.zeros(len(game.test), bool); first[:half] = True
    rows = []
    full_mask = game.full_mask
    def util(mask, sel): return -float(daily[mask][sel].mean())
    a1 = {"LOO": loo_values(lambda mm: util(mm, first), game.n_players), "Shapley": exact_shapley(lambda mm: util(mm, first), game.n_players), "Banzhaf": exact_banzhaf(lambda mm: util(mm, first), game.n_players)}
    for name, a in a1.items():
        pred = np.array([sum(a[i] for i in range(game.n_players) if (g >> i) & 1) for g in removal])
        for label, sel in [("same half (first)", first), ("next half (transfer)", ~first)]:
            act = np.array([util(full_mask, sel) - util(full_mask & ~g, sel) for g in removal])
            rows.append({"method": name, "scored_on": label, "spearman": float(spearmanr(pred, act).statistic)})
    tr = pd.DataFrame(rows); tr.to_csv(out / f"transfer_{m}.csv", index=False)
    print("\nD9 transfer: values from the first half of the test span\n", tr.round(3).to_string(index=False))

    # D7: feasibility; M1: extrapolation
    sizes = {mask: int(game.rows_for_mask(mask).sum()) for mask in range(full_mask + 1)}
    print(f"\nD7 feasibility: smallest nonempty coalition has {min(v for k, v in sizes.items() if k)} rows; coalitions below min_rows: {sorted(game.fallbacks)}")
    top = keep[f"remove {game.band_names[-1]}"]
    print(f"M1 check: share of top-band test days outside the training feature box without the top band: "
          f"{1 - game.in_range_selector(top)[game.test_band == game.n_players - 1].mean():.2f}; with all data: {1 - game.in_range_selector(np.ones(len(game.train), bool))[game.test_band == game.n_players - 1].mean():.2f}")


if __name__ == "__main__":
    main()
