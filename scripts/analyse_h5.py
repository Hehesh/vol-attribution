"""H5: is prospective transfer of reliance on a contiguous episode state-conditioned? (PREREG.md A9)

python scripts/analyse_h5.py --tag har --model HAR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.exp_analysis import load, rho
from src.forecasting import DEFAULT_DATASET_PATH, load_forecasting_data
from src.stats import default_block_length, stationary_bootstrap_indices

KINDS_F = (10, 25)
FUTURE = (1, 2, 3)          # window indices 1..3 = windows 2..4 in PREREG wording


def cells_for_origin(o, info, log_rv):
    K, p = int(o["K"]), int(o["position"])
    shap = np.vstack([o["perm_marg_A"][:, :, 0], o["perm_marg_B"][:, :, 0]]).mean(0)
    preds_block = {"Shapley": shap, "LOO": o["loo"][:, 0], "Recency": -o["age"],
                   "StateSimilarity": -np.abs(o["block_mean_log_rv"] - o["context_state"])}
    sd_block = float(np.nanstd(o["block_mean_log_rv"]))
    spans = o["window_pos"] if "window_pos" in o else np.array([[p + 22 * w, p + 22 * w + 21] for w in range(4)])
    window_state = [float(np.nanmean(log_rv[a:b + 1])) for a, b in spans]
    s0 = window_state[0]
    rows = []
    for w in FUTURE:
        s_w = window_state[w]
        shift = abs(s_w - s0) / sd_block
        for f in KINDS_F:
            sets = o[f"test_contig_{f}_sets"].astype(float)
            y = o[f"test_contig_{f}_effect"][:, w]
            for m, v in preds_block.items():
                rows.append({"origin": info["index"], "window": w, "f": f, "method": m, "state_shift": shift,
                             "rho": rho(sets @ v, y)})
    return rows


def group_means(df, origins, transition_cut):
    """Mean rho in non-transition and transition cells for the resampled origin list."""
    parts = pd.concat([df[df.origin == o] for o in origins])
    t = parts["state_shift"] > transition_cut
    return parts.loc[~t, "rho"].mean(), parts.loc[t, "rho"].mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", type=Path, default=REPO_ROOT / "outputs/exp")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/exp_analysis")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATASET_PATH, help="Daily dataset the run was made on.")
    args = ap.parse_args()
    log_rv = load_forecasting_data(args.data)["log_rv_1"].to_numpy()
    rows = []
    for path in sorted((args.dir / args.tag).glob("origin_*.npz")):
        o = load(path)
        info = json.loads(str(o.pop("meta")))
        rows += cells_for_origin(o, info, log_rv)
    df = pd.DataFrame(rows)
    cut = float(df.drop_duplicates(["origin", "window"])["state_shift"].median())
    origins = np.sort(df.origin.unique())
    n = len(origins)
    idx = stationary_bootstrap_indices(n, default_block_length(n), np.random.default_rng(0), args.draws)
    out = []
    for m, d in df.groupby("method"):
        by = {o: g for o, g in d.groupby("origin")}
        d2 = pd.concat(by.values())
        est_n, est_t = group_means(d2, origins, cut)
        boots = np.array([group_means(d2, origins[ix], cut) for ix in idx])
        diff = boots[:, 0] - boots[:, 1]
        out.append({"hyp": "H5", "model": args.model, "method": m, "rho_no_transition": est_n,
                    "lo_n": np.nanpercentile(boots[:, 0], 2.5), "hi_n": np.nanpercentile(boots[:, 0], 97.5),
                    "rho_transition": est_t, "lo_t": np.nanpercentile(boots[:, 1], 2.5), "hi_t": np.nanpercentile(boots[:, 1], 97.5),
                    "diff": est_n - est_t, "diff_lo": np.nanpercentile(diff, 2.5), "diff_hi": np.nanpercentile(diff, 97.5)})
        d2.to_csv(args.out / args.tag / f"h5_cells_{m}.csv", index=False) if (args.out / args.tag).exists() else None
    res = pd.DataFrame(out)
    # Shapley minus each baseline in transition cells
    sh = {o: g for o, g in df[df.method == "Shapley"].groupby("origin")}
    extra = []
    for base in ("Recency", "StateSimilarity", "LOO"):
        b = {o: g for o, g in df[df.method == base].groupby("origin")}
        def stat(ix):
            a = pd.concat([sh[o] for o in ix]); c = pd.concat([b[o] for o in ix])
            t = a["state_shift"].to_numpy() > cut
            return a.rho.to_numpy()[t].mean() - c.rho.to_numpy()[t].mean()
        s = np.array([stat(origins[ix]) for ix in idx])
        extra.append({"hyp": "H5", "model": args.model, "contrast": f"Shapley - {base} in transition cells",
                      "est": stat(origins), "lo": np.nanpercentile(s, 2.5), "hi": np.nanpercentile(s, 97.5)})
    dest = args.out / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    res.to_csv(dest / "h5.csv", index=False)
    pd.DataFrame(extra).to_csv(dest / "h5_vs_baselines.csv", index=False)
    print(f"transition cut (shift in block s.d.): {cut:.3f}; cells {len(df)}; origins {n}")
    print(res.round(3).to_string())
    print(pd.DataFrame(extra).round(3).to_string())


if __name__ == "__main__":
    main()
