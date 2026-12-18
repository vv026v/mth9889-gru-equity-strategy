# MTH9889: Does temporal information improve systematic equity allocation?

## Research question and result

We compare a small GRU alpha model with an ElasticNet / random-forest / XGBoost ensemble, an MLP control, and a fixed 50/50 GRU–ML score blend. The primary model is specified in advance as `gru_12w_seed42`; window and seed variations are robustness analyses, not a test-set model-selection procedure.

The primary GRU has a higher realized net Sharpe than the corrected ML baseline. The experiment does not establish a statistically significant positive mean-return improvement after the planned multiple-comparison adjustment.

The evaluated period contains **107 nonoverlapping weekly holding intervals**, from execution on **2018-11-05** to liquidation on **2020-11-23**. There are **9 walk-forward refits**. The baseline net Sharpe is **0.265**, versus **0.342** for the primary GRU and **0.263** for the blend. These are observations from this supplied dataset, not evidence of future profitability.

## Data and investable universe

The course provides adjusted stock prices, share volume, static sector labels, and daily Fama–French five factors. Select the top 100 names by average share volume during **2013-01-01 through 2013-12-31**, requiring 180 observed formation-period prices. Freeze that universe before both fitting and evaluation. Do not select names by future coverage or use full-period volume. The exact ranking is in `universe.csv`.

The supplied 504-name universe is not a historical constituent/delisting database. Fixing the selection date removes future-volume selection but **does not remove source survivorship bias**. Sector labels and adjusted-price vintage are also supplied snapshots. Results are conditional on this dataset, not a survivorship-free S&P 500 replication. The formation year is an ex-ante design choice, not tuned on backtest performance.

## Signal, target, and execution timing

Features use information through Friday close. Orders execute at the close of the next available trading day, usually Monday; positions are held until the corresponding close one week later. Stock returns and FF factors are measured over that exact interval. A target is usable for training only after its exit date has passed. The strategy therefore never assumes it can trade at the same closing price that generated its signal.

At signal time t, estimate each stock's five factor betas using the latest 52 weekly observations. Define the target as the subsequent holding-period stock return minus the matched risk-free return and the five realized factor returns multiplied by those **signal-time** betas. Cross-sectionally standardize that realized residual. This is a realized factor-adjusted return proxy, not a directly tradable pure-alpha return. Daily factor legs are compounded using the same convention as the course baseline; compounding daily long-short factor returns is an approximation to an exactly rebalanced multi-day factor decomposition.

The original notebook shifted a rolling historical regression intercept by one week. Because that intercept can already be computed from information available at the signal date, it is not the same forecasting problem. We correct the label for **every** model and do not claim direct comparability with the original notebook's printed results.

## Features, models, and validation

All models use the same 21 features: four momentum horizons, two reversal measures, three volatility horizons, volatility ratio, lagged-return autocorrelation, RSI, Bollinger position, normalized MACD, two moving-average distances, and five FF betas. Each feature is standardized across stocks on the same signal date and clipped to ±5. Missing values are never backward-filled; stock/date eligibility requires a complete longest-lookback sequence, common to all model comparisons.

The ML baseline averages three regressors. ElasticNet selects alpha from 0.001 / 0.01 / 0.1 using chronological validation; random forest uses 64 trees, depth 6 and minimum leaf 30; XGBoost uses 80 trees, depth 3, learning rate 0.05 and L2 regularization 5. These are controlled baseline model families, not a literal replay of all original hyperparameters.

The MLP uses the current 21 features and one 16-unit ReLU layer. The GRU uses one recurrent layer with 16 hidden units and a dropout-0.1 linear output head. It minimizes MSE on standardized residual targets, with AdamW (learning rate 0.001, weight decay 0.001), gradient clipping at 1, batches of 512, at most 20 epochs, and validation early stopping (patience 4). There is no state carried between different stocks or overlapping samples. Both architectures have a linear scalar output; the MLP is a simple nonlinear control, not a parameter-count-matched proof of temporal causality.

Refit every 13 weeks. Each refit uses the latest 156 matured weekly labels, with the last 26 dates reserved for validation. Purge training labels that mature after the first validation signal. All models fit on the same earlier training rows; validation rows are used for tuning/early stopping, not model fitting. Between refits, weights are frozen while new signal-time features are evaluated. `timing_audit.csv` records all boundaries and maturity dates. The late-2018 to 2020 evaluation is out of sample for each fit, but includes adaptive use of earlier matured test-period observations in later walk-forward fits, as a live updating strategy would.

## Risk model, portfolio, and costs

All models share the same Ledoit–Wolf covariance estimator on the latest 52 weekly returns, annualized by 52. An alpha score is a ranking signal; it is not passed to the optimizer as a raw return. Instead, cross-sectionally standardize and clip scores to ±3 and multiply by a historical training-only residual scale, then annualize by 52. This is a fixed heuristic calibration, not an unbiased expected-return estimator.

Solve one consistent convex mean–variance objective: expected alpha minus 5/2 times annual variance minus 0.1 times squared weights. Enforce full investment, long-only positions, at most 2% per stock and 25% per sector. We use CVXPY directly rather than the baseline's PyPortfolioOpt wrapper. Holding one optimization objective fixed isolates the signal-model comparison; it does not reproduce all original optimizer variants.

Rebalance weekly. Compute turnover against **drifted pre-trade weights across the full universe**, including sold-out holdings. Deduct 10 basis points per unit of absolute traded notional, including initial purchases and terminal liquidation. This is the full L1 turnover convention, not half turnover. Costs reduce capital before the next return is applied. No leverage, borrowing, market-impact model, or changing spread is assumed. Missing returns on held names cause an error rather than being silently replaced by zero. The FF market benchmark uses identical holding dates, without transaction costs; it is a contextual benchmark rather than a constrained 100-stock comparator.

## Out-of-sample performance

| strategy         | CAGR   |   Sharpe |   Sortino | Max Drawdown   |   Calmar | Win Rate   | Avg Turnover   |
|:-----------------|:-------|---------:|----------:|:---------------|---------:|:-----------|:---------------|
| ml_ensemble      | 4.96%  |    0.265 |     0.371 | -43.22%        |    0.115 | 57.94%     | 40.89%         |
| mlp              | 11.38% |    0.477 |     0.664 | -40.11%        |    0.284 | 61.68%     | 47.47%         |
| gru_4w_seed42    | 7.37%  |    0.342 |     0.475 | -40.98%        |    0.18  | 59.81%     | 33.12%         |
| gru_12w_seed42   | 7.42%  |    0.342 |     0.482 | -41.67%        |    0.178 | 59.81%     | 32.59%         |
| gru_26w_seed42   | 6.58%  |    0.316 |     0.443 | -41.68%        |    0.158 | 59.81%     | 32.85%         |
| gru_12w_seed7    | 6.70%  |    0.321 |     0.44  | -41.90%        |    0.16  | 60.75%     | 39.24%         |
| gru_12w_seed2026 | 3.91%  |    0.234 |     0.325 | -42.31%        |    0.092 | 57.01%     | 35.30%         |
| gru_ml_blend     | 4.85%  |    0.263 |     0.363 | -44.08%        |    0.11  | 59.81%     | 35.60%         |
| market_benchmark | 17.45% |    0.703 |     1.001 | -33.86%        |    0.515 | 63.55%     | 0.00%          |

![Equity and drawdown](equity_drawdown.png)

CAGR includes the first holding period. Drawdown starts from initial wealth 1. Sharpe uses matched weekly excess returns; Sortino uses the root mean square of negative excess returns across **all** periods. Annualization uses 52 weeks. Turnover includes initial and final trades. Small samples, changing regimes, and serial dependence limit precision.

## Prediction quality and ablations

| model            |   mean_rank_ic |   ic_std |   positive_ic_fraction |    mse |
|:-----------------|---------------:|---------:|-----------------------:|-------:|
| elasticnet       |         0.0216 |   0.1803 |                 0.2523 | 1.0001 |
| random_forest    |         0.0217 |   0.1485 |                 0.6168 | 1      |
| xgboost          |         0.0202 |   0.1568 |                 0.5421 | 1.0024 |
| ml_ensemble      |         0.0178 |   0.1668 |                 0.5234 | 0.9996 |
| mlp              |         0.0253 |   0.1424 |                 0.514  | 1.0036 |
| gru_4w_seed42    |         0.0219 |   0.178  |                 0.5327 | 1.0027 |
| gru_12w_seed42   |         0.0298 |   0.1705 |                 0.5794 | 1.0015 |
| gru_26w_seed42   |         0.0286 |   0.1677 |                 0.5607 | 1.0015 |
| gru_12w_seed7    |         0.0141 |   0.1684 |                 0.5701 | 1.005  |
| gru_12w_seed2026 |         0.0101 |   0.1779 |                 0.5327 | 1.0039 |
| gru_ml_blend     |         0.027  |   0.1731 |                 0.5421 | 1.632  |

Rank IC is the within-date Spearman correlation of scores and realized factor-adjusted labels. MSE is informative for trained target predictions, but the blend is a standardized score combination, so its MSE is not directly comparable as a calibrated prediction. Positive IC need not improve long-only portfolio performance after risk constraints and trading costs.

![Window and seed sensitivity](ablations.png)

The 4/12/26-week comparison uses the same eligible stocks/dates and training targets. The three seeds at 12 weeks measure optimization variability, not uncertainty from sampling new market histories. Review `subperiods.csv` for pre-2020 versus 2020 behavior and `cost_sensitivity.csv` for 0/10/25/50-bps cost scenarios with unchanged predictions/weights. These exploratory comparisons are not used to choose a winning configuration after viewing the test period.

### What these comparisons actually show

- **Nonlinearity versus temporal information.** The MLP's net Sharpe is 0.477, versus 0.342 for the primary GRU. A GRU–ML difference alone cannot establish that recurrence is responsible: the simpler current-feature neural control is an essential comparison.
- **Window length.** Net Sharpe across the fixed-seed window study is 4 weeks: 0.342, 12 weeks: 0.342, 26 weeks: 0.316. These point estimates do not justify selecting the best window after seeing the test period; the primary 12-week choice remains fixed.
- **Initialization variability.** Across the specified 12-week GRU seeds, net Sharpe ranges from 0.234 to 0.342, compared with the ML baseline's 0.265. The seed study should be read as sensitivity, not independent replications of market history.
- **Prediction versus implementation.** Primary GRU mean rank IC is 0.0298, compared with ML's 0.0178; average full-L1 turnover is 32.59% versus 40.89%. The experiment changes both ranking and resulting turnover, so their contributions to net performance are not causally isolated.
- **Blending is not automatically beneficial.** The fixed blend's net Sharpe is 0.263. Its score weights were not optimized on the test set. An improved IC does not guarantee a higher constrained portfolio Sharpe.

Cost sensitivity (fixed predictions and target weights):

| strategy       |   cost_bps |    CAGR |   Sharpe |
|:---------------|-----------:|--------:|---------:|
| ml_ensemble    |          0 |  0.0721 |   0.3357 |
| ml_ensemble    |         10 |  0.0496 |   0.2654 |
| ml_ensemble    |         25 |  0.0166 |   0.1599 |
| ml_ensemble    |         50 | -0.0361 |  -0.0162 |
| gru_12w_seed42 |          0 |  0.0926 |   0.3974 |
| gru_12w_seed42 |         10 |  0.0742 |   0.3416 |
| gru_12w_seed42 |         25 |  0.0472 |   0.2577 |
| gru_12w_seed42 |         50 |  0.0037 |   0.1177 |
| gru_ml_blend   |          0 |  0.0681 |   0.3235 |
| gru_ml_blend   |         10 |  0.0485 |   0.2632 |
| gru_ml_blend   |         25 |  0.0198 |   0.1726 |
| gru_ml_blend   |         50 | -0.0264 |   0.0214 |

Subperiod evidence, with the split set at the start of 2020 rather than a hindsight-selected market turning point:

| strategy         | period   |    CAGR |   Sharpe |   Max Drawdown |
|:-----------------|:---------|--------:|---------:|---------------:|
| ml_ensemble      | pre_2020 |  0.1037 |   0.5276 |        -0.153  |
| ml_ensemble      | 2020     | -0.0182 |   0.1531 |        -0.4322 |
| gru_12w_seed42   | pre_2020 |  0.1059 |   0.5229 |        -0.1766 |
| gru_12w_seed42   | 2020     |  0.0336 |   0.2741 |        -0.4167 |
| gru_ml_blend     | pre_2020 |  0.1049 |   0.522  |        -0.1673 |
| gru_ml_blend     | 2020     | -0.0219 |   0.147  |        -0.4408 |
| market_benchmark | pre_2020 |  0.166  |   0.8527 |        -0.1611 |
| market_benchmark | 2020     |  0.1859 |   0.6589 |        -0.3386 |

These tables describe where differences arise; they do not prove a stable regime-dependent edge. In particular, a pattern concentrated in 2020 needs independent validation outside this short crisis-heavy period.


![First-fit learning curve](learning_curve.png)

The training/validation gap and selected epochs across refits are recorded in `learning_curves.csv` and `training_log.csv`. Validation stopping, small hidden width, dropout, weight decay, clipping, pooled stock training, and restricted model choices mitigate overfitting; none guarantees generalization. Overlapping sequences and correlated stocks mean the row count overstates independent information.

## Statistical comparison

| strategy       |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   sharpe_difference |   sharpe_ci_low |   sharpe_ci_high |   mean_p_value |   block_weeks |   bootstrap_samples |   holm_p_value |
|:---------------|-------------------------:|--------------:|---------------:|--------------------:|----------------:|-----------------:|---------------:|--------------:|--------------------:|---------------:|
| mlp            |                  0.05207 |       0.00416 |        0.09989 |             0.2117  |         0.05205 |          0.49518 |        0.03598 |             8 |                2000 |        0.10795 |
| gru_12w_seed42 |                  0.0233  |      -0.02622 |        0.06821 |             0.07615 |        -0.11528 |          0.26421 |        0.33833 |             8 |                2000 |        0.67666 |
| gru_ml_blend   |                  0.0004  |      -0.03741 |        0.03219 |            -0.00223 |        -0.10804 |          0.14144 |        0.98051 |             8 |                2000 |        0.98051 |

Use a paired circular block bootstrap with 2000 replicates and 8-week blocks. Resample the same dates for candidate, baseline and risk-free returns. Report percentile intervals for annualized mean-return and Sharpe differences. The two-sided mean-return p-value uses centered differences under the null. Apply Holm adjustment to the three planned comparisons (MLP, primary GRU, blend) against ML. The Sharpe interval is descriptive; it is not a separate multiple-testing-adjusted significance test. Short, crisis-heavy samples and the chosen block length limit inference; bootstrap results are not proof of a stable edge.

## Interpretation and limitations

The primary GRU has a higher realized net Sharpe than the corrected ML baseline. The experiment does not establish a statistically significant positive mean-return improvement after the planned multiple-comparison adjustment. Plausible explanations for weak or unstable gains include low residual-return signal-to-noise, limited independent time observations, regime change during 2020, redundancy of lag information already summarized by momentum/volatility features, and constraints that compress differences in target weights. These are hypotheses consistent with the design, not causal findings.

The primary result should be interpreted alongside the MLP, window/seed variability, IC, costs and subperiods. A stronger architecture is not automatically a better trading strategy. Do not select the best reported seed or window as a validated winner. The project has a single short evaluation era; a longer untouched historical constituent dataset and an external replication would be needed for stronger claims.

## Reproducibility and provenance

Run `python scripts/fetch_data.py`, `python -m pytest -q`, then `python scripts/run_experiment.py`. Set `RUN_TRAINING=True` in the enhanced notebook to run the same pipeline interactively. The default notebook loads the saved experiment and displays its evidence. Full source is in `src/equity/`, exact configuration in `config.json`, data checksums in `data_manifest.json`, and installed versions in `environment.txt`. Seeds are fixed; hardware/library differences can still alter numerical paths.

The course assignment and original notebook are attributed to Oualid Missaoui, *Deep Learning in Finance, Baruch MFE Fall 2026*, repository `omroot/DLinFinance-BaruchMFE2026`, snapshot `5e769a452bd9e9b09a8d38986d250093e8643e81`. Original materials remain separately identified. This implementation and analysis were prepared with AI assistance; the student should verify, understand, and disclose assistance according to course rules. No claim of independent manual authorship is made.
