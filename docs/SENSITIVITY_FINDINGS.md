# How to present the new experiments: training-history length and simple allocation

Branch: `vv_tmp`. Based on main `057b532`; main, lding and Rose were not changed, and the original slides were not replaced.
Both groups were added after the test period had already been seen; they are exploratory analyses, not confirmation on independent new samples.

## 1. Training history: not the GRU input sequence length

The input is fixed at 12 weeks and 21 features; what changes is the window of mature historical labels used for training and validation: 52/156/260 weeks.
The 26-week validation and the purge are fixed; after the number of epochs is chosen, the model is retrained on all mature labels. 3 seeds per setting, 9 refits, the same 107 holding periods.
The 5-year group has only 251 weeks in its first window and 260 afterwards. The alpha scale (156 weeks) and the 52-week covariance are fixed.

| History window   | CAGR   |   Sharpe |   rank IC | Max drawdown   |   Sharpe before 2020 |   Sharpe in 2020 subsample |
|:-----------------|:-------|---------:|----------:|:---------------|---------------------:|---------------------------:|
| 1 years          | 4.93%  |    0.262 |    0.0433 | -36.85%        |                0.831 |                     -0.092 |
| 3 years          | 2.86%  |    0.182 |    0.0214 | -36.22%        |                0.627 |                     -0.092 |
| 5 years          | 5.05%  |    0.267 |    0.0154 | -34.02%        |                0.487 |                      0.148 |

- 1 years vs 3 years: annualized mean return difference +2.12%, 95% interval [-0.71%, +5.10%], Holm p=0.324.
- 5 years vs 3 years: annualized mean return difference +1.87%, 95% interval [-2.32%, +6.80%], Holm p=0.424.

For the primary GRU comparisons, no mean difference passes the 5% Holm threshold, so no window can be picked from point estimates as a confirmed best.
The 2020 split is used to interpret the results; one short-term improvement cannot be taken as proof of adapting to market regime changes.

### Why is the 3-year group not the 0.205 on the slides?

This experiment retrained all three groups together on this machine; the 3-year GRU gives 0.182, while the saved main result on the slides is 0.205.
The platform and dependency stack differ, and some validation early-stopping epochs differ as well; the difference is not attributed to any single factor.
Comparing history lengths must use the same-environment 3-year rerun as the control; new 1-year or 5-year models cannot be compared causally with an old model from another environment.
Environment, early-stopping records and week-by-week differences are saved. The allocation experiment directly reuses the saved main scores, so the original rule still reproduces 0.205 exactly.

![History length](../results_training_windows/training_windows.png)

## 2. The same GRU scores under simpler allocation: what happens?

Rank-proportional: stocks are ranked 1 to 100 from lowest to highest and bought in proportion to rank; shifted-score-proportional: scores are standardized, clipped to +/-3, shifted by 3.01 and allocated proportionally.
When a cap binds, proportional water-filling enforces the 2% stock and 25% sector caps; full investment, long-only and 10 bps costs are unchanged.
Neither rule uses the covariance to choose stock weights. ML and MLP got the same comparison; the full table is in the detailed report.

| Rule                       | CAGR   |   Sharpe | Max drawdown   | Turnover   | Equal-weight overlap   |
|:---------------------------|:-------|---------:|:---------------|:-----------|:-----------------------|
| Original mean-variance     | 3.46%  |    0.205 | -35.84%        | 15.66%     | 51.4%                  |
| Rank-proportional          | 10.17% |    0.432 | -38.83%        | 13.25%     | 75.4%                  |
| Shifted-score-proportional | 10.17% |    0.431 | -38.96%        | 7.91%      | 86.6%                  |
| Equal-weight benchmark     | 9.93%  |    0.422 | -39.18%        | 2.78%      | 100%                   |

- Rank-proportional vs the original rule: annualized mean return difference +7.37%, 95% interval [-0.58%, +16.19%], Holm p=0.130.
- Shifted-score-proportional vs the original rule: annualized mean return difference +7.38%, 95% interval [-0.03%, +15.65%], Holm p=0.130.

For the primary GRU allocation comparisons, the mean differences against the original rule still do not pass the 5% Holm threshold.
The two simple GRU rules beat equal weight by only about 0.14 and 0.15 percentage points a year in mean return, with a Holm p of 1.000 for both.
A higher Sharpe point estimate is not a significant win over equal weight, and a gain in return cannot be called stronger predictive ability: the input scores and the IC did not change at all.

### Closer to equal weight is an important clue

The original GRU portfolio overlaps equal weight by about 51% in weights; rank allocation about 75%; shifted-score allocation about 87%.
The simple rules hold 100 stocks, against about 53 for the original optimizer; shifted-score allocation cuts turnover from about 15.7% to 7.9%.
At the same time, annualized volatility of the simple rules rises to about 28.7%-28.8% (24.6% originally) and max drawdown goes from about -35.8% to about -38.8% to -39.0%.
So they are not better on every risk and return measure. The result is consistent with less concentrated betting, being closer to equal weight and lower costs, but the mechanisms are not causally decomposed one by one.

![Allocation comparison](../results_simple_allocation/allocation_comparison.png)

## 3. Effect on the conclusions of the original slides

We can no longer summarize all experiments, including the new rules, as 'no model has a Sharpe above equal weight': the simple GRU point estimates are indeed slightly higher than equal weight.
It can be changed to: **no reliable evidence of beating equal weight was obtained; model performance depends on the conversion from scores to weights, and the weak performance under the original optimizer cannot be attributed entirely to the prediction model.**

Two new backup slides are suggested, showing the table and the figure first and then explaining the uncertainty:

1. **Does more training history help?** Stress that training history differs from input length; show the same-environment control; do not pick the best number of years after the fact.
2. **Does simpler allocation help?** Show the allocation difference for the same scores; list equal weight, drawdown, turnover and weight overlap side by side; do not show only the higher Sharpe.

The original slide deck was not modified; this is added material for the team to decide whether to include.

## 4. Full evidence and reproduction

- [Training-window detailed report](../results_training_windows/REPORT.md)
- [Simple-allocation detailed report](../results_simple_allocation/REPORT.md)
- [Experiment design](WINDOW_ALLOCATION_STUDY_PLAN.md)
- [Run script](../scripts/run_sensitivity_study.py)
- [Simple-allocation implementation](../src/equity/simple_allocation.py)

40 tests pass; the full results were additionally checked for label maturity, purge, consistent shared benchmarks, the 107-week sample count, full investment, and stock and sector caps.
Re-trading the saved scores with the original optimizer matches the main weekly returns with a maximum difference of about 2.3e-13; the check file is baseline_reproduction.csv.
All p-values refer to the mean return difference; the intervals are item-by-item bootstrap intervals, and the Holm correction is applied to the p-values of the corresponding comparison family.
