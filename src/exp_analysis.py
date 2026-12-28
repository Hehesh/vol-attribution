"""Offline analysis of raw coalition-utility files written by scripts/run_exp.py (see PREREG.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV

FRACTIONS = (10, 25, 50, 75)
METHODS = ("LOO", "Shapley", "Banzhaf", "Datamodel")


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


# -- value estimators from stored raw samples --------------------------------------------------
def shapley(o, w, half, n=None):
    m = o[f"perm_marg_{half}"][:n, :, w]
    return m.mean(axis=0)


def banzhaf(o, w, half, n=None):
    members, util = o[f"bz_members_{half}"][:n].astype(float), o[f"bz_util_{half}"][:n, w]
    inside = members.T @ util / np.maximum(members.sum(0), 1)
    outside = (1 - members).T @ util / np.maximum((1 - members).sum(0), 1)
    return inside - outside


def datamodel(o, w, rows=slice(None)):
    X, y = o["dm_members"][rows].astype(float), o["dm_util"][rows, w]
    return RidgeCV(alphas=np.logspace(-2, 3, 6)).fit(X, y).coef_


def size_matched(o, w, f, halves=("A", "B")):
    """Uniform weight on coalition sizes from (1-f)K to K-1 (PREREG A1), from permutation marginals."""
    K = int(o["K"])
    lo = int(round((1 - f / 100) * K))
    num, cnt = np.zeros(K), np.zeros(K)
    for h in halves:
        sel = o[f"perm_pos_{h}"] >= lo                      # (P, K)
        num += (o[f"perm_marg_{h}"][:, :, w] * sel).sum(0)
        cnt += sel.sum(0)
    return num / np.maximum(cnt, 1)


def pooled(o, w):
    n_dm = len(o["dm_members"])
    return {"LOO": o["loo"][:, w],
            "Shapley": np.vstack([o["perm_marg_A"][:, :, w], o["perm_marg_B"][:, :, w]]).mean(0),
            "Banzhaf": (banzhaf(o, w, "A") + banzhaf(o, w, "B")) / 2,
            "Datamodel": datamodel(o, w)}


# -- per-origin tables -----------------------------------------------------------------------------
def fidelity_rows(o, meta):
    """Group-removal fidelity. `values_window` is the window the block values were estimated on; `window` is the window
    in which the removal effects are measured. values_window == window: same-window (explanatory) fidelity.
    values_window == 0, window >= 1: prospective transfer (values from the value window, effects in a later window)."""
    rows = []
    W = o["full"].shape[0]
    vals_by_window = {w: pooled(o, w) for w in range(W)}

    def score(vals, vw, w):
        for kind in ("rand", "contig"):
            for f in FRACTIONS:
                sets = o[f"test_{kind}_{f}_sets"].astype(float)
                eff = o[f"test_{kind}_{f}_effect"][:, w]
                preds = {m: sets @ v for m, v in vals.items()}
                preds["SizeMatched"] = sets @ size_matched(o, vw, f)
                for m, p in preds.items():
                    rows.append({**meta, "window": w, "values_window": vw, "kind": kind, "f": f, "method": m, "rho": rho(p, eff)})

    for w in range(W):
        score(vals_by_window[w], w, w)
    for w in range(1, W):
        score(vals_by_window[0], 0, w)
    return rows


def reliability_rows(o, meta, budgets=(10, 25, 50, 100, 200)):
    """Split-half rank reliability (window 0 and 1) by matched budget P' x K fits per half."""
    P = o["perm_marg_A"].shape[0]
    K = int(o["K"])
    half = len(o["dm_members"]) // 2
    rows = []
    for w in (0, 1):
        for b in sorted({x for x in budgets if x <= P} | {P}):
            rows.append({**meta, "window": w, "budget_perms": b, "method": "Shapley",
                         "reliability": rho(shapley(o, w, "A", b), shapley(o, w, "B", b))})
            rows.append({**meta, "window": w, "budget_perms": b, "method": "Banzhaf",
                         "reliability": rho(banzhaf(o, w, "A", b * K), banzhaf(o, w, "B", b * K))})
        n = P * K
        rows.append({**meta, "window": w, "budget_perms": P, "method": "Datamodel",
                     "reliability": rho(datamodel(o, w, slice(0, n)), datamodel(o, w, slice(n, 2 * n)))})
        rows.append({**meta, "window": w, "budget_perms": P, "method": "LOO", "reliability": 1.0})
    for s1, s2 in (("fn1", "fn2"),):                       # fit-noise arm, XGBoost only
        if f"{s1}_loo" in o:
            for w in (0, 1):
                rows.append({**meta, "window": w, "budget_perms": 0, "method": "LOO_fitnoise",
                             "reliability": rho(o[f"{s1}_loo"][:, w], o[f"{s2}_loo"][:, w])})
                rows.append({**meta, "window": w, "budget_perms": 0, "method": "Shapley_fitnoise",
                             "reliability": rho(o[f"{s1}_perm_marg"][:, :, w].mean(0), o[f"{s2}_perm_marg"][:, :, w].mean(0))})
    return rows


def window_rows(o, meta):
    """H3 ingredients: within-window split-half reliability, and cross-window correlation using
    independent halves (A at window w0 versus B at window w1, and the reverse). PREREG A2."""
    W = o["full"].shape[0]
    rows = []
    est = {"Shapley": lambda w, h: shapley(o, w, h),
           "Banzhaf": lambda w, h: banzhaf(o, w, h)}
    for m, fn in est.items():
        A = [fn(w, "A") for w in range(W)]
        B = [fn(w, "B") for w in range(W)]
        for w1 in range(1, W):
            rows.append({**meta, "method": m, "w0": 0, "w1": w1, "r0": rho(A[0], B[0]), "r1": rho(A[w1], B[w1]),
                         "rho_obs": np.nanmean([rho(A[0], B[w1]), rho(B[0], A[w1])])})
    for w1 in range(1, W):
        rows.append({**meta, "method": "LOO", "w0": 0, "w1": w1, "r0": 1.0, "r1": 1.0,
                     "rho_obs": rho(o["loo"][:, 0], o["loo"][:, w1])})
    return rows


def curve_rows(o, meta):
    if "curve_marg" not in o:
        return []
    R = o["curve_marg"].shape[2]
    rows = []
    for bi, (b, lab) in enumerate(zip(o["curve_blocks"], o["curve_labels"])):
        for si, k in enumerate(o["curve_sizes"]):
            x = o["curve_marg"][bi, si, :, 0]
            rows.append({**meta, "block": int(b), "class": str(lab), "size": int(k), "size_frac": k / o["K"],
                         "m": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(R)),
                         "m_w1": float(o["curve_marg"][bi, si, :, 1].mean())})
    return rows


def analyse_dir(directory, model):
    tables = {"fidelity": [], "reliability": [], "windows": [], "curves": []}
    for path in sorted(Path(directory).glob("origin_*.npz")):
        o = load(path)
        import json
        info = json.loads(str(o.pop("meta")))
        meta = {"model": model, "origin": info["origin"], "index": info["index"], "K": int(o["K"])}
        tables["fidelity"] += fidelity_rows(o, meta)
        tables["reliability"] += reliability_rows(o, meta)
        tables["windows"] += window_rows(o, meta)
        tables["curves"] += curve_rows(o, meta)
    return {k: pd.DataFrame(v) for k, v in tables.items()}
