"""Selection regret under a known break (H4).

A HAR-type log-variance process calibrated to SPY (`config/oracle_dgp.json`; same process as the oracle
calibration) with one regime change from A to B at `break_day`, scaled by `gap` (0 = stationary control).
At each evaluation origin t the four sample rules are fitted on the rows matured by t and frozen. Their
*expected* future QLIKE over the next `horizon` sessions is the oracle (mean over fresh continuations from
the origin state). A selector uses only the realized path: trailing mean QLIKE of each rule over the last V
matured origins (every rule refitted daily, as in the empirical design). Regret = oracle loss of the
chosen policy minus the lowest oracle loss over the menu.

Simplification, stated: the oracle freezes parameters over the evaluation horizon (the empirical design
refits daily). The proxy for variance is the latent variance itself (no measurement noise).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.conversion import log_smearing

CAL = json.loads((Path(__file__).resolve().parents[1] / "config/oracle_dgp.json").read_text())
RULES = {"expanding": None, "roll250": 250, "roll500": 500, "roll1000": 1000}
NAMES = list(RULES)


def regime_params(gap, regime):
    """(c, slopes, sigma) of regime A (calibration) or B (slopes halved, mean +0.8, sigma x1.25) scaled by gap."""
    slopes = np.array([CAL["b1"], CAL["b5"], CAL["b22"]])
    mean_a, sigma_a = CAL["mean"], CAL["sigma"]
    w = gap if regime == "B" else 0.0
    sl = slopes + w * (slopes * 0.5 - slopes)
    mean = mean_a + w * 0.8
    sig = sigma_a + w * (sigma_a * 1.25 - sigma_a)
    return mean * (1 - sl.sum()), sl, sig


def step(buf, regime, gap, noise):
    """One HAR step on log variance for a (paths, 22) buffer of the latest values."""
    c, sl, sig = regime_params(gap, regime)
    return c + sl[0] * buf[:, -1] + sl[1] * buf[:, -5:].mean(1) + sl[2] * buf.mean(1) + sig * noise


def simulate_path(n, gap, break_day, rng, burn=300):
    """Log-variance path of length n (after a burn-in in regime A); regime B from index `break_day`."""
    total = n + burn
    y = np.empty(total)
    buf = (CAL["mean"] + CAL["sigma"] * rng.normal(size=(1, 22)))
    for t in range(total):
        regime = "B" if t - burn >= break_day else "A"
        v = step(buf, regime, gap, rng.normal(size=1))[0]
        y[t] = v
        buf = np.concatenate([buf[:, 1:], [[v]]], axis=1)
    return y[burn:]


def har_features(y):
    """HAR trio at every index (NaN until 22 values exist), same definitions as the data pipeline."""
    rv = np.exp(y)
    c = np.concatenate([[0.0], np.cumsum(rv)])
    f = np.full((len(y), 3), np.nan)
    for t in range(21, len(y)):
        f[t] = [y[t], np.log((c[t + 1] - c[t - 4]) / 5), np.log((c[t + 1] - c[t - 21]) / 22)]
    return f


def fit_rule(feats, y, t, window, smear=False):
    """Least-squares HAR on rows s <= t-1 with a target at s+1 <= t, last `window` rows (None = all).

    With `smear` the intercept is shifted by the log of this fit's Duan factor, so every forecast made from the
    coefficients (trailing, oracle and combination) is the corrected one.
    """
    lo = 21
    rows = np.arange(lo, t)                       # feature index s, target y[s+1]
    if window is not None:
        rows = rows[-window:]
    design = np.column_stack([np.ones(len(rows)), feats[rows]])
    beta, *_ = np.linalg.lstsq(design, y[rows + 1], rcond=None)
    if smear:
        beta[0] += log_smearing(y[rows + 1], design @ beta)
    return beta


def predict(beta, f):
    return beta[0] + f @ beta[1:]


def qlike_log(y_true, y_pred):
    d = y_true - y_pred                            # log(a/f)
    return np.expm1(d) - d


def trailing_losses(feats, y, t, validation, smear=False):
    """(validation, n_rules + 1) QLIKE of origins t-validation..t-1 (targets matured by t); last column = combination."""
    out = np.empty((validation, len(NAMES) + 1))
    for k, s in enumerate(range(t - validation, t)):
        preds = np.array([predict(fit_rule(feats, y, s, w, smear), feats[s]) for w in RULES.values()])
        out[k, :-1] = qlike_log(y[s + 1], preds)
        out[k, -1] = qlike_log(y[s + 1], np.log(np.exp(preds).mean()))
    return out


def oracle_losses(feats, y, t, gap, break_day, burn_offset, rng, paths=200, horizon=250, smear=False):
    """Expected QLIKE of each frozen rule (and the combination) over `horizon` fresh sessions from origin t."""
    betas = [fit_rule(feats, y, t, w, smear) for w in RULES.values()]
    buf = np.tile(y[t - 21:t + 1], (paths, 1))
    window = np.empty((paths, horizon))
    for h in range(horizon):
        regime = "B" if (t + 1 + h) >= break_day else "A"
        v = step(buf, regime, gap, rng.normal(size=paths))
        window[:, h] = v
        buf = np.concatenate([buf[:, 1:], v[:, None]], axis=1)
    full = np.concatenate([np.tile(y[t - 21:t + 1], (paths, 1)), window], axis=1)      # (paths, 22 + horizon)
    rv = np.exp(full)
    c = np.concatenate([np.zeros((paths, 1)), np.cumsum(rv, axis=1)], axis=1)
    idx = np.arange(21, 21 + horizon)               # feature index for forecasting full[:, idx + 1]
    f = np.stack([full[:, idx], np.log((c[:, idx + 1] - c[:, idx - 4]) / 5), np.log((c[:, idx + 1] - c[:, idx - 21]) / 22)], axis=2)
    target = full[:, idx + 1]
    preds = np.stack([predict(b, f) for b in betas], axis=0)             # (rules, paths, horizon)
    loss = [qlike_log(target, p).mean() for p in preds]
    comb = qlike_log(target, np.log(np.exp(preds).mean(axis=0))).mean()
    return np.array([*loss, comb])


def run_replication(seed, gap, break_day=2500, n=3400, origins=range(2300, 3101, 100), validations=(125, 250, 500),
                    paths=200, horizon=250, smear=False):
    rng = np.random.default_rng(seed)
    y = simulate_path(n, gap, break_day, rng)
    feats = har_features(y)
    rows = []
    for t in origins:
        oracle = oracle_losses(feats, y, t, gap, break_day, 0, rng, paths, horizon, smear)
        trail = trailing_losses(feats, y, t, max(validations), smear)
        best = int(np.argmin(oracle[:-1]))
        for v in validations:
            chosen = int(np.argmin(trail[-v:, :-1].mean(axis=0)))
            rows.append({"seed": seed, "gap": gap, "origin": t, "since_break": t - break_day, "validation": v,
                         "chosen": chosen, "best": best, "oracle_best_loss": oracle[best],
                         "loss_adaptive": oracle[chosen], "loss_expanding": oracle[0], "loss_roll500": oracle[2],
                         "loss_combination": oracle[-1], "loss_best_static": oracle[:-1].min(),
                         "val_adv_roll500_vs_expanding": trail[-v:, 0].mean() - trail[-v:, 2].mean(),
                         "oracle_adv_roll500_vs_expanding": oracle[0] - oracle[2]})
    return rows
