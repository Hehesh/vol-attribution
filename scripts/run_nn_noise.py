"""NN seed-noise study: are block values reproducible when only the random initialisation changes?

For two origins, values are computed under independent seed sets: single networks (A, B) and
three-network ensembles (A, B). Reliability is the rank correlation between the two seed sets.
Signal-to-noise compares the typical size of a block's LOO effect with the seed-to-seed
standard deviation of the full-data utility.
"""
# Import torch BEFORE anything that loads xgboost (conflicting OpenMP runtimes on macOS).
import torch  # noqa: F401
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.forecasting import load_forecasting_data
from src.games import CachedGame, loo_values, orderings, permutation_shapley
from src.utility import BlockGame

LAGS = [f"lag_{k}" for k in range(22)]
CONFIGS = {"single_A": (0,), "single_B": (1,), "ensemble_A": (0, 1, 2), "ensemble_B": (3, 4, 5)}
_DATA = None


def _init():
    global _DATA
    d = load_forecasting_data()
    _DATA = d.assign(**{f"lag_{k}": d["log_rv_1"].shift(k) for k in range(22)})


def _task(args):
    date, name, seeds, perms, order_seed, smear = args
    game = BlockGame(_DATA, date, "NN", horizon=22, feature_columns=LAGS, seeds=seeds, epochs=150, smear=smear)
    value = CachedGame(game, game.n_players)
    order_list = orderings(game.n_players, perms, order_seed)
    shap, _, _ = permutation_shapley(value, game.n_players, order_list=order_list)
    return {"origin": date, "config": name, "loo": loo_values(value, game.n_players), "shapley": shap,
            "full_utility": value(game.full_mask)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--origins", nargs="+", default=["2016-01-04", "2020-01-02"])
    parser.add_argument("--permutations", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="nn_noise")
    parser.add_argument("--smear", action="store_true", help="Duan-corrected forecasts.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/layer_c")
    args = parser.parse_args()
    tasks = [(d, n, s, args.permutations, 99, args.smear) for d in args.origins for n, s in CONFIGS.items()]
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        results = list(pool.map(_task, tasks))
    rows, utility_rows = [], []
    for date in args.origins:
        r = {x["config"]: x for x in results if x["origin"] == date}
        for kind, (a, b) in (("single network", ("single_A", "single_B")), ("3-network ensemble", ("ensemble_A", "ensemble_B"))):
            for method in ("loo", "shapley"):
                rows.append({"origin": date, "network": kind, "method": method,
                             "rank_correlation_between_seed_sets": spearmanr(r[a][method], r[b][method]).statistic})
        utility_rows.append({"origin": date, "full_utility_single_A": r["single_A"]["full_utility"],
                             "full_utility_single_B": r["single_B"]["full_utility"],
                             "median_abs_loo_single": float(np.median(np.abs(r["single_A"]["loo"]))),
                             "median_abs_loo_ensemble": float(np.median(np.abs(r["ensemble_A"]["loo"])))})
    out = args.output_dir / args.tag
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "reliability.csv", index=False)
    pd.DataFrame(utility_rows).to_csv(out / "utility_noise.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(utility_rows).to_string(index=False))


if __name__ == "__main__":
    main()
