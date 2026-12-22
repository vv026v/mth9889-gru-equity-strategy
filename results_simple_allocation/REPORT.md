# Simpler allocation rules experiment (vv_tmp)

Based on the saved scores of main `057b532`; nothing was retrained, and no best model was picked from the new training windows.

## Rules

- mean_variance: the original mean-variance rule with the L2 penalty.
- rank_proportional: each week stocks are ranked from 1 to N from low to high and weighted in proportion to rank; ties take the average rank.
- shifted_score_proportional: the standardized, clipped (+/-3) score from the original portfolio code, shifted by +3.01 and weighted proportionally.
- Both simple rules use proportional water-filling to meet full investment, the 2% stock cap and the 25% sector cap, and use neither a covariance objective nor an expected-alpha scale.
- All strategies keep the same stocks, dates, 10 bps costs and drifted-turnover accounting, and the initial build and final liquidation are still charged. Equal weight and zero-alpha minimum variance are the common benchmarks.

## Results

| allocation                 | strategy     | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   |   Names Held |   EqualWeight Overlap |
|:---------------------------|:-------------|:-------|---------:|:---------------|:---------------|-------------:|----------------------:|
| mean_variance              | ml_ensemble  | 1.39%  |    0.131 | -40.15%        | 30.41%         |       53.523 |                 0.516 |
| mean_variance              | mlp_ens      | 2.66%  |    0.176 | -37.60%        | 28.48%         |       53.308 |                 0.516 |
| mean_variance              | gru_12w_ens  | 3.46%  |    0.205 | -35.84%        | 15.66%         |       52.935 |                 0.514 |
| mean_variance              | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          |      100     |                 1     |
| mean_variance              | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          |       56.57  |                 0.531 |
| rank_proportional          | ml_ensemble  | 9.68%  |    0.412 | -40.81%        | 27.33%         |      100     |                 0.753 |
| rank_proportional          | mlp_ens      | 9.14%  |    0.398 | -40.24%        | 23.48%         |      100     |                 0.753 |
| rank_proportional          | gru_12w_ens  | 10.17% |    0.432 | -38.83%        | 13.25%         |      100     |                 0.754 |
| rank_proportional          | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          |      100     |                 1     |
| rank_proportional          | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          |       56.57  |                 0.531 |
| shifted_score_proportional | ml_ensemble  | 10.23% |    0.43  | -39.97%        | 15.54%         |      100     |                 0.876 |
| shifted_score_proportional | mlp_ens      | 9.67%  |    0.415 | -39.64%        | 13.57%         |      100     |                 0.871 |
| shifted_score_proportional | gru_12w_ens  | 10.17% |    0.431 | -38.96%        | 7.91%          |      100     |                 0.866 |
| shifted_score_proportional | equal_weight | 9.93%  |    0.422 | -39.18%        | 2.78%          |      100     |                 1     |
| shifted_score_proportional | min_variance | 7.11%  |    0.355 | -32.10%        | 8.06%          |       56.57  |                 0.531 |

## Paired comparison against the original allocation rule

| model       | strategy                   | annual_mean_difference   | mean_ci_low   | mean_ci_high   |   holm_p_value |
|:------------|:---------------------------|:-------------------------|:--------------|:---------------|---------------:|
| ml_ensemble | rank_proportional          | +8.86 pp                 | +1.07 pp      | +17.63 pp      |          0.105 |
| ml_ensemble | shifted_score_proportional | +9.25 pp                 | +2.44 pp      | +16.97 pp      |          0.06  |
| mlp_ens     | rank_proportional          | +7.14 pp                 | -0.51 pp      | +15.92 pp      |          0.105 |
| mlp_ens     | shifted_score_proportional | +7.61 pp                 | +0.88 pp      | +15.53 pp      |          0.105 |
| gru_12w_ens | rank_proportional          | +7.37 pp                 | -0.58 pp      | +16.19 pp      |          0.13  |
| gru_12w_ens | shifted_score_proportional | +7.38 pp                 | -0.03 pp      | +15.65 pp      |          0.13  |

The two GRU allocation comparisons form the primary Holm family; the four MLP and ML comparisons form a secondary family. The mean-return difference intervals are item-by-item intervals; Sharpe-difference intervals are in the CSV.
Tests against equal weight and the zero-alpha portfolio are in significance_vs_benchmarks.csv, corrected for each benchmark across all models x rules.

## How to read it

The IC of the same scores is exactly unchanged; the change comes from the conversion of scores to weights. Simple allocation is usually closer to equal weight and holds more stocks; if performance improves, it cannot be attributed directly to stronger predictive ability.
Also check the equal-weight overlap, turnover and the return difference against equal weight; if it is only closer to equal weight, it may mainly have reduced the original concentration risk and trading cost.
The comparison removes the original covariance optimization and the alpha scale together; it is not the pure effect of a single risk-aversion coefficient.
This is still an exploratory experiment on the same known test period; the new rule must not be declared best after the fact just because it has the highest Sharpe.

## Validation

Re-trading with the original optimizer matches the main weekly returns to within 1e-5; the actual difference is in baseline_reproduction.csv. Equal weight, minimum variance and market weekly returns are identical across the three rule sets.
Stock and sector constraints, full investment and time ordering were all checked; the environment is in environment.json.

![Allocation](allocation_comparison.png)

Reproduce with `python scripts/run_sensitivity_study.py --part allocations`. The main results and slides are unchanged.
