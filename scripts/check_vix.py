"""VIX provenance and alignment check for the regime game (no experiment results)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.forecasting import load_forecasting_data
from src.regime_game import RegimeGame, build_regime_frame, load_vix, BAND_NAMES

vix = load_vix("data/raw/VIX_History.csv")
data = load_forecasting_data()
obs = data.dropna(subset=["realized_variance"])
print(f"VIX: {vix.index.min().date()} to {vix.index.max().date()}, {len(vix)} rows, min {vix.min():.2f}, max {vix.max():.2f}, nonpositive {(vix<=0).sum()}")
missing = obs.loc[~obs.date.isin(vix.index), "date"]
print(f"SPY observed days {len(obs)}; without a VIX close: {len(missing)}", missing.dt.date.astype(str).tolist()[:10])
frame = build_regime_frame(data, vix)
print(f"supervised rows with VIX: {len(frame)}; corr(log_rv_1, log VIX) = {np.corrcoef(frame.log_rv_1, np.log(frame.vix))[0,1]:.3f}")
for end in ("2014-12-31", "2016-12-31"):
    g = RegimeGame(frame, end, model="HAR")
    print(f"train_end {end}: train rows {len(g.train)}, test rows {len(g.test)}, cuts (p10,p50,p90) = {np.round(g.cuts,2)}")
    print("  train rows per band:", dict(zip(BAND_NAMES, np.bincount(g.train_band, minlength=4))),
          "| test days per band:", dict(zip(BAND_NAMES, np.bincount(g.test_band, minlength=4))))
