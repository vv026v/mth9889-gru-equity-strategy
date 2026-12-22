# MTH9889 project guide and defense preparation

This project asks: with the same stock universe, risk model, portfolio constraints and trading costs, does adding historical sequence information improve stock alpha prediction and portfolio performance?

## What v2 (the lding branch) changed, and why

A review of the v1 result files found several problems that made the experiment unable to tell the models apart. v2 keeps the data, universe, features, labels and trade timing unchanged and changes only the items below:

| Problem in v1 | Evidence | Change in v2 |
|---|---|---|
| Optimizer saturated | 49% of weights at the 2% cap and 49% at zero; a one-standard-deviation score meant about 150% a year of alpha, so the risk term barely mattered | Grinold-Kahn calibration: alpha = IC x residual volatility x z-score, with an IC prior of 0.05 (plus sensitivity at 0.02 / 0.10 / the v1 way) |
| No naive benchmark | Every strategy trailed the market by 5-11% a year | Equal-weight (1/N) and zero-alpha minimum-variance portfolios added, with identical constraints, dates and costs |
| ElasticNet constant half the time | In 5 of 9 refits the validation MSE was exactly 1.000 (all coefficients zero) | Penalty chosen by validation IC, so an all-zero solution cannot be selected; the ensemble averages standardized scores |
| A bug in the IC summary | Weeks with undefined IC were counted as negative | Undefined weeks are counted separately |
| The networks learned almost nothing | Median validation MSE of about 1.000 (the same as predicting 0); early stopping jumped around on noise | A per-date correlation (IC) loss, with early stopping on validation IC |
| Sensitivity to the random seed | Three seeds gave Sharpe 0.23-0.34 | The main model is now a 3-seed average (the seeds were already fixed in v1); the MLP control also uses 3 seeds |
| The latest 26 weeks used only for validation | The model lagged by at least half a year | After the epoch / penalty is chosen, retrain on all mature labels |

In the defense, say up front: the v2 changes were designed after seeing the v1 test-period results, so the v1 versus v2 comparison is not a strict out-of-sample test. For that reason the v2 code and parameters were committed and pushed on their own before the run (the "Pre-register v2 design" commit), and the run was done only once. Each change targets a mechanism visible in the v1 diagnostics (saturated weights, constant predictions, flat validation loss), not a performance number.

Two new analyses were added:
- **Attribution (2x2):** the predictions saved by v1 and v2 are each re-traded under the v1 (uncalibrated) and v2 (IC-calibrated) portfolio rules, to separate the contribution of "a better signal" from "better portfolio construction".
- **Robustness:** the 100 stocks are re-selected by 2013 dollar volume (instead of share volume), and the whole pipeline is rerun.

## What was actually done

1. Used the course-provided prices, volumes, sector classification and Fama-French five-factor data.
2. Selected 100 stocks using only the 2013 average volume, and froze the universe afterwards.
3. Built 21 technical and factor-exposure features.
4. Compared a traditional ML ensemble, an MLP, a GRU, and a fixed-weight GRU + ML ensemble.
5. Ran 4/12/26-week window controls for the GRU, and three random seeds for the 12-week model.
6. Ran rolling training, strictly time-ordered validation, and a weekly backtest including trading costs.
7. Produced performance, rank IC, cost sensitivity, sub-period results and paired block-bootstrap tests.

## What happens in a week

Take a Friday as the signal date:

- After the Friday close, predictions are produced from the features and return history known up to that day.
- The portfolio is executed at the next trading day's close, normally the following Monday, shifted for holidays.
- It is held until the close of the corresponding trading day a week later.
- Only after that holding period ends can the true label for this sample enter the training set.

So training cannot simply be "take all rows before the signal date". Among the most recent rows, some future holding periods have not yet ended and their labels are still unknown. The code filters with an explicit `exit_date`, and `timing_audit.csv` stores the boundaries of each training and validation window.

## What the predicted alpha is

First, estimate each stock's five-factor betas from the 52 weeks before the signal time; then subtract from the future holding-period stock return the risk-free return and the part explained by the five factors; finally standardize the remaining returns across stocks on the same date.

This label is a proxy for the realized, factor-adjusted future return. It is not a risk-free alpha that can be traded alone, and it is not a rolling-regression intercept. Future factor returns are used only to build already-mature training labels and for after-the-fact evaluation; they are not features for the current prediction.

The original notebook used the historical rolling-regression intercept, shifted by one week, as the label. Here the label is corrected uniformly for all models, so this project compares "corrected traditional models and deep models" and its numbers cannot be compared directly with the original notebook's printed output.

## Why the MLP control is needed

If only tree models and the GRU were compared, a change in effect could come from the network's nonlinear capacity or from historical information. The MLP sees only the current week's features and gives a simple neural-network control; the GRU then adds the time dimension.

However, the MLP and the GRU have different numbers of parameters, so this is not a strictly causal experiment that isolates time information. The window control, the seed control and the stability of the results need to be read together.

## How to interpret the results

- **Rank IC:** whether the model ranks stocks that later do better higher.
- **Sharpe / Sortino:** return earned for taking total risk or downside risk.
- **Max drawdown / Calmar:** the worst loss while holding, and how well returns compensate for it.
- **Turnover:** whether the signal causes frequent trading; here the L1 measure of all purchase and sale amounts is used.
- **Cost sensitivity:** whether higher trading fees change the conclusion when predictions and target weights stay fixed.
- **Seed control:** whether the result depends on one network initialization. The best seed must not be picked as the main result.
- **Significance tests:** whether an improvement in a point estimate could be just sample variation. A large p-value does not prove two models are identical; it only means the current test has no sufficient evidence for a return difference. v2 has two families of tests: A compares each model with the ML baseline, B compares each signal with its own zero-alpha minimum-variance portfolio.
- **Equal-weight / minimum-variance benchmarks:** portfolios that use no signal under the same universe, constraints and costs. A model must beat them first to show the signal itself has value.

The v1 main model is the 12-week GRU with seed 42; the v2 main model is specified in advance as the 3-seed average (42 / 7 / 2026) of the 12-week GRU. The other windows and single seeds are for robustness analysis and are not used to pick a winner afterwards.

## Limitations to acknowledge proactively

The course data is not a database of historical constituents and delistings, so survivorship bias remains. Sectors are a static classification. The test period is short and includes the 2020 shock. The data vintage of the historical adjusted prices is also not point-in-time. Rolling sequences overlap and stocks are correlated, so the number of training rows cannot be treated as the number of independent samples. Predicting mean returns is very hard, and a complex model does not necessarily beat a traditional one.

These limitations do not go away because a GRU or a bootstrap was used. The value of the project is in clearly showing the experimental design, the results and their scope. The final conclusions are in `results/REPORT.md` and `results/SUMMARY.md`.

## File entry points

- `notebooks/systematic_equity_strategy_enhanced.ipynb`: the executed main submission file.
- `results/REPORT.md`: the full analysis report.
- `results/SUMMARY.md`: a short summary of the results.
- `src/equity/data.py`: data, features, targets and time boundaries.
- `src/equity/models.py`: the models and their training.
- `src/equity/portfolio.py`: risk estimation, alpha calibration, weight constraints, the equal-weight benchmark, drift and costs.
- `src/equity/signals.py`: score standardization, ensembling and IC statistics.
- `src/equity/experiment.py`: orchestration of the whole experiment.
- `tests/test_integrity.py`: checks for future information, trade timing, costs and metrics, and for the v2 alpha calibration, IC loss and benchmarks (22 tests).
- `results/v1_original_spec/`: reference results from rerunning the original v1 code locally (used for the attribution analysis).
- `results/robustness_dollar_volume/`: robustness results for selecting stocks by dollar volume.

The implementation and report used AI assistance. Before submitting, understand the main code and disclose the assistance as the course requires.
