"""Known GARCH DGP: distinguish state memory from learning parameters."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.attribution import block_attribution
from src.models import garch11_variance

TRUE_PARAMETERS = {"omega": 0.000002, "alpha": 0.08, "beta": 0.90, "mu": 0.0}


def simulate_garch(n=1500, burn_in=500, seed=42):
    omega, alpha, beta = (TRUE_PARAMETERS[k] for k in ("omega", "alpha", "beta"))
    rng = np.random.default_rng(seed)
    innovations = rng.normal(size=n + burn_in)
    h = np.empty(len(innovations))
    returns = np.empty(len(innovations))
    h[0] = omega / (1 - alpha - beta)
    for t in range(len(h)):
        if t:
            h[t] = omega + alpha * returns[t - 1] ** 2 + beta * h[t - 1]
        returns[t] = np.sqrt(h[t]) * innovations[t]
    data = pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=n),
                         "daily_return": returns[burn_in:], "realized_variance": h[burn_in:]})
    # The variance column is the oracle latent variance, NOT measured daily RV.
    data["log_rv_1"] = np.log(data["realized_variance"])
    for window in (5, 22):
        data[f"log_rv_{window}"] = np.log(data["realized_variance"].rolling(window).mean())
    return data


def fixed_parameter_check(data):
    """Perturb one squared shock, holding all later observed shocks fixed.

    For forecast h[t+1], perturbing r[s]^2 by delta gives
    alpha * beta**(t-s) * delta. This is not retraining attribution.
    """
    omega, alpha, beta = (TRUE_PARAMETERS[k] for k in ("omega", "alpha", "beta"))
    origin = len(data) - 2
    delta = omega / (1 - alpha - beta)
    returns = data["daily_return"].iloc[:origin + 1].to_numpy()

    def filter_to_origin(perturb_position=None):
        shocks = returns.copy()
        if perturb_position is not None:
            shocks[perturb_position] = np.sqrt(shocks[perturb_position] ** 2 + delta)
        residuals, h = garch11_variance([omega, alpha, beta], shocks, 0)
        return omega + alpha * residuals[-1] ** 2 + beta * h[-1]

    baseline = filter_to_origin()
    rows = []
    for age in (0, 1, 2, 5, 10, 22, 44, 66, 100):
        measured = filter_to_origin(origin - age) - baseline
        analytic = alpha * beta ** age * delta
        rows.append({"age_trading_days": age, "measured_variance_change": measured,
                     "analytic_variance_change": analytic, "absolute_error": abs(measured - analytic)})
    return pd.DataFrame(rows)


def run_simulation(n=1500, burn_in=500, seed=42, max_blocks=None):
    data = simulate_garch(n, burn_in, seed)
    check = fixed_parameter_check(data)
    np.testing.assert_allclose(check["measured_variance_change"], check["analytic_variance_change"], rtol=1e-6, atol=1e-16)
    attribution, changes = block_attribution(data, [data.iloc[-1]["date"]], models=("GARCH",), max_blocks=max_blocks)
    fitted = changes.drop_duplicates("parameter").set_index("parameter")["baseline"]
    parameters = pd.DataFrame([{"parameter": name, "true": value, "fitted": fitted[name]}
                               for name, value in TRUE_PARAMETERS.items()])
    return data, check, attribution, changes, parameters
