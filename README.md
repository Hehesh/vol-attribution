# Training-data attribution for volatility forecasts

Forecasting models are typically trained on an arbitrary window of history, say the last decade or the last 60 months. I found this common practice unsettling, so I decided to investigate this under the lens of data attribution. Which parts of the historical data actually help a forecast, and can we say so in a principled way?

Data attribution assigns a value to blocks of training data, based on how much it contributes to a model's performance. This methodology gives a rare explanation from the data side: why a did model do  well or poorly in some period, which episodes most contributed to the forecast? I hope the following lays groundwork for rigorous debate amongst practitioners. Attribution can be a technical language that lets practitioners talk precisely about their modeling decisions as they relate to data.

I defined a limited universe of forecasting models and attribution methods:

**Forecasters** 
- HAR is a simple linear forecaster and a standard benchmark. 
- XGBoost is non-linear and more flexible, so it can use the data in more complicated ways.

**Attribution methods** 
- Leave-one-out (LOO) begins with a full history and removes a block of data. This is the most natural formulation of data attribution because it considers the realized path versus a counterfactual that isolates one observation. In theory, it falls short because interactions between two blocks that contain the same information look unimportant when the other is present. In other words, redundant blocks are underweighted. 
- Data Shapley and Banzhaf values consider interactions. They average over many subsets of data to compute a block's contribution. Such subsets may include permutations of data that are only half or a quarter of the entire dataset. These methods may comprehensively evaluate many counterfactuals, but it may be argued that certain reorganized histories are not realistic.  

## Main findings

**1. Attribution values describe forecasting loss, but do not extrapolate out-of-sample.** 

I attribute forecasting loss on SPY realized variance to blocks of history, for HAR and XGBoost models. Each point is one attribution arm (daily or weekly horizon, session or total variance, and information set) crossed with one removal-set type (random or contiguous blocks removed). The filled markers indicate how well block values predict the effect of removing the blocks on the window the values came from, and the open markers do the same on later windows.

![Transfer of attribution values across windows](outputs/figures/make_readme_figures/fig_fidelity_transfer.png)

Same-window ranked correlations of attribution values and their removal effects on forecasting loss is high. r-values were about 0.8 for HAR for all three methods. For XGBoost, Shapley and Banzhaf have similar removal effects and perform better than LOO about 0.6 against 0.4. They fall to roughly zero on later windows for every method and model.

**2. Realized paths deviate from the expected path in a white noise process.**

Describing forecasting loss is insufficient to establish data attribution as a useful methodology. I continue in simulations where the "oracle" is the value each block of history would have on average across many possible future. In theory, it is what we would want attribution to recover. On the left, block value rank correlations across evaluation windows are plotted when the time series follows the same function. The right side tests how those rank correlations between the oracle and realized block values change when the history contains a break in its behavior.

![Realized values against oracle values](outputs/figures/make_readme_figures/fig_oracle.png)

While the oracle values remain stable across periods, their values computed from a single realized path do not agree with the following period. Much of what looks important in one period does not carry over to the next under the simulation methodology. When the data-generating process is altered, recovery of the oracle actually improves for the HAR model, reaching about 0.6 for LOO, but barely moves for the flexible XGBoost model. No method recovers the oracle reliably. 

**3. Longer evaluation periods help, but only slowly.**

Given that attribution values do not extrapolate ("transfer") across evaluation windows and that there is little agreement between realized values and oracle values, I wanted to see if the evaluation period mattered. Using the same simulation, I tested how long the evaluation period needs to be for realized values to converge towards the oracle value. The figure compares agreement with the oracle for evaluation windows from 5 to 66 trading days which are roughly one quarter.

![Agreement with oracle by evaluation-window length](outputs/figures/make_readme_figures/fig_window_length.png)

Agreement rises with window length, from about 0.07 at 5 days to 0.24 for Shapley and 0.17 for LOO at 66 days. However, the gains are so slow that even a quarter of data yields little convergence with the oracle values. In addition to this impracticability, longer windows also cover more time in which the market itself may change. In other words, the latent volatility-generating process need not be stationary over an extended period. My simulation keeps the process stable, so it cannot measure that cost. To do so would reveal a chicken and egg paradox, where exploration of nonstarionarity on time series statistics cannot be done well without knowledge of the underlying nonstationarity. In the context of my work, I caution against extending the evaluation window.

Overall, interactions between blocks of data do matter. The effect is greater in the flexible model (XGBoost), where Shapley and Banzhaf outperform LOO. Attribution methods that incorporate interactions are shown to differ theoretically for the linear forecaster HAR, but in practice matter little, perhaps because there is no precisely redundant data point in my sample. Furthermore, the values computed over one evaluation window do not carry over to subsequent windows. Finally, extending the evaluation window improves transfer across periods marginally. 

For a practitioner, the attribution values as presented here are useful only in retrospect. They explain what happened over the window they were computed on, and are not yet a reliable guide to what data to keep for the next forecast.

## Future Directions

The cooperative game theory attribution methods above differ in how they weight training sets by size. Shapley weights every size equally, which claim equal importance to the full history, the near-empty history, and the half-history. Banzhaf, on the other hand, weights every training set equally, which concentrates the weight on sets of about half the full sample. A generalization of these concepts, which violates Shapley's efficiency axiom, is Beta Shapley, which generalizes this with a Beta-distributed weight over size. A natural next step is to put the most weight near the full sample, since that is the model a practitioner actually deploys (LOO is the limiting case), and to fit the Beta parameters to the data to see which weighting the problem supports. A larger study across models, loss functions and assets would show how far any of this generalizes. The case of similarly performing LOO, Shapley, and Banzhaf for HAR in real data also begs the question whether any market data is actually redundant.

## Data

[data/README.md](data/README.md) lists the input files and how to build the derived datasets. No data files are included in the repository.

## Experiments and pipeline

Library code is in `src/` (data in `src/data/`, models and forecasting, attribution games in `src/games.py` and `src/utility.py`, analysis in `src/exp_analysis.py` and `src/stats.py`). Pipeline scripts are in `scripts/`: `run_*` produce results, `analyse_*` summarise them.

Each experiment has one master script in `experiments/` that lists its inputs, settings and ordered steps, and calls the pipeline scripts:

| Master script | Experiment |
|---|---|
| `01_data.py` | Build the daily and weekly datasets, option-implied volatility |
| `02_block_attribution_daily.py` | LOO, Shapley and Banzhaf values for blocks of history, daily horizon |
| `03_block_attribution_weekly.py` | The same at the weekly horizon, with overnight variance and implied-volatility signals |
| `04_oracle_calibration.py` | Simulated break with a known answer: evaluation noise, window length, variance decomposition |
| `05_simulation_and_spy_origins.py` | Regime-switching simulation and many real-series forecast origins |
| `06_regime_game.py` | Removing volatility regimes from training, against a calibrated null |
| `07_training_window_selection.py` | Expanding versus rolling and adaptive training windows |
| `08_placebo_and_summary.py` | Placebo predictors and the summary of all results |
| `09_figures_and_tables.py` | Figures and tables from saved results |

```sh
python experiments/02_block_attribution_daily.py --dry-run   # print the commands without running them
python experiments/02_block_attribution_daily.py             # run every step
python experiments/02_block_attribution_daily.py --cluster   # write the per-origin tasks for a Slurm job array
```

Figure and table builders write to `outputs/figures/<script name>/` and `outputs/tables/<script name>/`, so a file's folder names the script that made it. Other flags: `--from-step N` and `--only N`. Collection steps are many independent tasks (one per origin or replication) and are meant for a cluster; templates are in `scripts/slurm/`.

## Setup

Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On macOS, import `torch` before `xgboost` in any new entry point, or the process crashes.

## Author's Note

At the end of the day, there is only so much that can be done by one penultimate Master's student within but a few weeks. I hope that this provides an enlightening basis for acadmics and practitioners interested in data attribution. Through the thesis-writing process, I realized the value of my interdisciplenary education in Data Science and Finance. With compute power being commercialized, I hope that machine learning will be more accessible to all and better adopted in the finance world. 

The above repository is an abridged version of my work resulting my Claremont McKenna College thesis submission *Training-Data Attribution for Volatility Forecasting Models* in December 2026. The edits focused on project organization and did not change the original code for the experiments. 

## AI Disclaimer

AI was used in this project to effectuate the analyses, literature review, and methodology designed by the author. The primary work of deciding research direction, data collection, quantitative and qualitative analysis, regression methodology, and findings interpretation remain the original work of the author. 
