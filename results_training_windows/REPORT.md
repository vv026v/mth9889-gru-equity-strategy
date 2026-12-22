# 1 / 3 / 5-year training-history experiment (vv_tmp)

Based on main `057b532`; all windows retrained on the same machine. An exploratory sensitivity experiment on a test period already seen, not confirmation on new samples.

## Setup

52 / 156 / 260 are the upper limits of the mature-label window including validation; the validation is a fixed 26 weeks with the original purge, and the first training fit uses 25 / 129 / typically 233 weeks respectively; after choosing the number of epochs the model is retrained on the whole window.
The 5-year group has only 251 weeks at first (keeping the original project's 2014 start) and 260 weeks afterwards. The 12-week GRU input, 3 seeds, 13-week refits and 107 test holding periods stay the same.
The alpha scale uses the 156-week historical residual scale throughout and the covariance stays at 52 weeks, so that training volume and position scale are not changed together. All portfolios are fully invested, long-only, with a 2% stock cap, a 25% sector cap and 10 bps costs.

## Full sample

|   history_weeks | strategy     | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   | Annual Volatility   |
|----------------:|:-------------|:-------|---------:|:---------------|:---------------|:--------------------|
|              52 | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          | 29.12%              |
|             156 | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          | 29.12%              |
|             260 | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          | 29.12%              |
|              52 | gru_12w_ens  | 4.93%  |    0.262 | -36.85%        | 17.04%         | 25.41%              |
|             156 | gru_12w_ens  | 2.86%  |    0.182 | -36.22%        | 16.47%         | 24.93%              |
|             260 | gru_12w_ens  | 5.05%  |    0.267 | -34.02%        | 19.83%         | 23.98%              |
|              52 | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          | 22.68%              |
|             156 | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          | 22.68%              |
|             260 | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          | 22.68%              |
|              52 | ml_ensemble  | 0.88%  |    0.113 | -40.62%        | 29.57%         | 26.19%              |
|             156 | ml_ensemble  | 1.15%  |    0.121 | -39.80%        | 30.10%         | 25.79%              |
|             260 | ml_ensemble  | 4.25%  |    0.236 | -35.29%        | 26.83%         | 23.94%              |
|              52 | mlp_ens      | 2.41%  |    0.169 | -39.57%        | 25.82%         | 25.82%              |
|             156 | mlp_ens      | 3.21%  |    0.197 | -37.50%        | 27.12%         | 25.08%              |
|             260 | mlp_ens      | 4.55%  |    0.248 | -34.44%        | 26.38%         | 23.85%              |

## Versus the 3-year group: training-window control within each model

| model       |   strategy | annual_mean_difference   | mean_ci_low   | mean_ci_high   |   holm_p_value |
|:------------|-----------:|:-------------------------|:--------------|:---------------|---------------:|
| ml_ensemble |         52 | -0.14 pp                 | -3.12 pp      | +2.76 pp       |          1     |
| ml_ensemble |        260 | +2.54 pp                 | -1.99 pp      | +8.79 pp       |          1     |
| mlp_ens     |         52 | -0.56 pp                 | -4.13 pp      | +2.63 pp       |          1     |
| mlp_ens     |        260 | +0.98 pp                 | -2.74 pp      | +5.58 pp       |          1     |
| gru_12w_ens |         52 | +2.12 pp                 | -0.71 pp      | +5.10 pp       |          0.324 |
| gru_12w_ens |        260 | +1.87 pp                 | -2.32 pp      | +6.80 pp       |          0.424 |

The intervals are item-by-item 95% intervals of the mean weekly return difference times 52, not CAGR differences. The two GRU mean-difference tests form their own Holm family; the four MLP/ML tests form a secondary family.
Sharpe-difference intervals are saved in a CSV. One window must not be declared an advantage just because it has the highest Sharpe.

## 2020 split (exploratory)

|   history_weeks | period      | strategy     |   Sharpe | CAGR    |   Weeks |
|----------------:|:------------|:-------------|---------:|:--------|--------:|
|              52 | 2020        | equal_weight |    0.329 | 5.96%   |      46 |
|             156 | 2020        | equal_weight |    0.329 | 5.96%   |      46 |
|             260 | 2020        | equal_weight |    0.329 | 5.96%   |      46 |
|              52 | before_2020 | equal_weight |    0.648 | 13.02%  |      61 |
|             156 | before_2020 | equal_weight |    0.648 | 13.02%  |      61 |
|             260 | before_2020 | equal_weight |    0.648 | 13.02%  |      61 |
|              52 | 2020        | gru_12w_ens  |   -0.092 | -8.02%  |      46 |
|             156 | 2020        | gru_12w_ens  |   -0.092 | -7.82%  |      46 |
|             260 | 2020        | gru_12w_ens  |    0.148 | 0.09%   |      46 |
|              52 | before_2020 | gru_12w_ens  |    0.831 | 15.88%  |      61 |
|             156 | before_2020 | gru_12w_ens  |    0.627 | 11.71%  |      61 |
|             260 | before_2020 | gru_12w_ens  |    0.487 | 8.96%   |      61 |
|              52 | 2020        | ml_ensemble  |   -0.256 | -13.88% |      46 |
|             156 | 2020        | ml_ensemble  |   -0.172 | -11.00% |      46 |
|             260 | 2020        | ml_ensemble  |    0.04  | -3.34%  |      46 |
|              52 | before_2020 | ml_ensemble  |    0.731 | 13.66%  |      61 |
|             156 | before_2020 | ml_ensemble  |    0.613 | 11.39%  |      61 |
|             260 | before_2020 | ml_ensemble  |    0.571 | 10.37%  |      61 |

Periods are split by signal date, and 2020 is part of the test period. The subsamples are short and must not be used to pick a window after the fact.

## Checks and limitations

Equal weight, minimum variance and market returns agree week by week across the three groups (assertion check). All label-maturity and purge dates pass the audit; the full record is in history_window_audit.csv.
Environment versions are in environment.json; numerical differences against the saved main results are in three_year_vs_saved_main.csv. The same-platform 3-year rerun is the statistical control; cross-platform differences are not attributed to history length.
The 1-year window keeps a fixed half-year validation and has few initial fitting samples, a design trade-off; multiple seeds are not extra independent market samples; survivorship bias and repeated analysis of the same test period remain limitations.

![Training windows](training_windows.png)

Reproduce with `python scripts/run_sensitivity_study.py --part histories`. The main results and slides are unchanged.
