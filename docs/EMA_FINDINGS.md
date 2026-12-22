**EMA-style training weights: experiment and conclusions**

This experiment is kept separate from the team main walkthrough and is saved on vv_tmp. Here EMA means exponentially decaying weights on historical training samples; it is neither a moving average of the prediction signal nor a change to the stock holding weights.

**Conclusion: all four weighted GRUs have a lower Sharpe than their uniform controls.** With the 1-year window, IC also falls after weighting; with the 3-year window, IC rises but returns fall. There is no significant IC improvement; for the 1-year window with a 26-week half-life, the annualized mean return difference is -1.93 percentage points, 95% interval [-3.42, -0.52] points, Holm p about 0.040, a significant deterioration rather than an improvement. The other GRU return differences are not significant.

**Method**

Weight proportional to 2^(-sample age/half-life). With a 26-week half-life the newest sample has weight 1, half a year ago 1/2 and one year ago 1/4; a 13-week half-life decays faster. The windows are fixed at 1 and 3 years, each run uniform, with a 26-week and with a 13-week half-life: 6 settings, all retrained.

The GRU and MLP use a date-weighted correlation loss; traditional ML uses the date's sample weights. Validation and out-of-sample evaluation stay equally weighted. Everything else is unchanged: 3 seeds, 12-week GRU input, 26-week validation, 13-week refits, original optimizer, 10 bps costs, 107 test weeks. The alpha scale is fixed at 156 weeks.

**GRU results**

| Training window   | Time weighting    |   Mean IC | Annualized return   |   Sharpe | Max drawdown   | Turnover   |
|:------------------|:------------------|----------:|:--------------------|---------:|:---------------|:-----------|
| 1 year            | Uniform           |    0.0433 | 4.93%               |    0.262 | -36.85%        | 17.04%     |
| 1 year            | 26-week half-life |    0.0362 | 2.84%               |    0.184 | -37.74%        | 16.59%     |
| 1 year            | 13-week half-life |    0.0309 | 3.76%               |    0.218 | -36.51%        | 17.62%     |
| 3 years           | Uniform           |    0.0214 | 2.86%               |    0.182 | -36.22%        | 16.47%     |
| 3 years           | 26-week half-life |    0.0347 | 1.46%               |    0.137 | -40.14%        | 16.45%     |
| 3 years           | 13-week half-life |    0.0291 | 0.76%               |    0.11  | -39.76%        | 17.76%     |

The equal-weight benchmark has a Sharpe of about 0.422 and an annualized return of 9.93%, identical in all 6 settings. The 3-year uniform setting here is the local rerun control with a Sharpe of about 0.182; do not confuse it with the 0.205 saved in main, which is a different run. Both uniform settings reproduce the earlier local experiment week by week.

**Versus uniform with the same window: reliability**

| variant               |   mean_ic_difference |   ic_ci_low |   ic_ci_high |   ic_holm_p | annual_mean_difference   | mean_ci_low   | mean_ci_high   |   mean_holm_p |
|:----------------------|---------------------:|------------:|-------------:|------------:|:-------------------------|:--------------|:---------------|--------------:|
| history_52w_half_26w  |              -0.0071 |     -0.0138 |       0.0002 |      0.1599 | -1.93 pp                 | -3.42 pp      | -0.52 pp       |        0.0400 |
| history_52w_half_13w  |              -0.0124 |     -0.0239 |      -0.0002 |      0.1599 | -1.13 pp                 | -3.19 pp      | +1.22 pp       |        0.9295 |
| history_156w_half_26w |               0.0133 |     -0.0060 |       0.0334 |      0.3898 | -0.92 pp                 | -6.25 pp      | +2.84 pp       |        0.9575 |
| history_156w_half_13w |               0.0077 |     -0.0138 |       0.0285 |      0.5027 | -1.66 pp                 | -6.55 pp      | +2.14 pp       |        0.9575 |

Return differences are the mean weekly return difference x 52, not CAGR differences. The GRU has 4 comparisons, with IC and return corrected by Holm separately; ML/MLP give 8 secondary comparisons. Intervals are item-by-item 95% block-bootstrap intervals, not simultaneous confidence intervals.

**Other models**

|   history_weeks | weighting   | strategy    |   mean_rank_ic | CAGR   |   Sharpe |
|----------------:|:------------|:------------|---------------:|:-------|---------:|
|              52 | uniform     | ml_ensemble |         0.0319 | 0.88%  |   0.1133 |
|              52 | uniform     | mlp_ens     |         0.0347 | 2.41%  |   0.1691 |
|              52 | half_26w    | ml_ensemble |         0.0280 | 2.20%  |   0.1613 |
|              52 | half_26w    | mlp_ens     |         0.0307 | 1.43%  |   0.1318 |
|              52 | half_13w    | ml_ensemble |         0.0257 | 2.35%  |   0.1674 |
|              52 | half_13w    | mlp_ens     |         0.0235 | 2.65%  |   0.1773 |
|             156 | uniform     | ml_ensemble |         0.0311 | 1.15%  |   0.1205 |
|             156 | uniform     | mlp_ens     |         0.0285 | 3.21%  |   0.1966 |
|             156 | half_26w    | ml_ensemble |         0.0332 | 1.97%  |   0.1512 |
|             156 | half_26w    | mlp_ens     |         0.0347 | 1.54%  |   0.1353 |
|             156 | half_13w    | ml_ensemble |         0.0216 | 1.87%  |   0.1476 |
|             156 | half_13w    | mlp_ens     |         0.0229 | 2.00%  |   0.1514 |

The Sharpe point estimate of traditional ML rises somewhat while the MLP changes inconsistently; neither their return differences nor their IC differences pass the Holm correction of their secondary comparisons, so this cannot be generalized to "all models are significantly worse", nor can it be said that EMA has reliable support.

**Before and after 2020: a descriptive check**

| variant               |   2020 |   before_2020 |
|:----------------------|-------:|--------------:|
| history_156w_half_13w | -0.216 |         0.651 |
| history_156w_half_26w | -0.215 |         0.736 |
| history_156w_uniform  | -0.092 |         0.627 |
| history_52w_half_13w  | -0.085 |         0.713 |
| history_52w_half_26w  | -0.156 |         0.739 |
| history_52w_uniform   | -0.092 |         0.831 |

For the 3-year window, both weightings have a slightly higher Sharpe before 2020 and, in the 2020 segment, fall from about -0.092 (uniform) to about -0.216; no trading advantage for coping with the 2020 change was observed. This describes a short subsample only, and is not a causal proof about the pandemic or a failure mechanism of weighting.



**How much historical information the exponential weighting actually removes**

| variant               |   effective_weeks | recent_26w_weight_share   |
|:----------------------|------------------:|:--------------------------|
| history_156w_half_13w |              37.5 | 75.0%                     |
| history_156w_half_26w |              72.7 | 50.8%                     |
| history_156w_uniform  |             156.0 | 16.7%                     |
| history_52w_half_13w  |              33.1 | 80.0%                     |
| history_52w_half_26w  |              45.0 | 66.7%                     |
| history_52w_uniform   |              52.0 | 50.0%                     |

effective_weeks = (sum w)^2 / sum w^2 only measures weight concentration; it does not mean these weeks are statistically independent. Although the 3-year 13-week-half-life setting keeps 156 weeks, its distant weights are very low, so it must not be treated as carrying the information of 156 equally weighted weeks.

**How to read it**

1-year window: uniform IC 0.0433, Sharpe 0.262. 26-week half-life IC 0.0362, Sharpe 0.184. 13-week half-life IC 0.0309, Sharpe 0.218. 

3-year window: uniform IC 0.0214, Sharpe 0.182. 26-week half-life IC 0.0347, Sharpe 0.137. 13-week half-life IC 0.0291, Sharpe 0.110. 

Significant mean IC differences for the GRU after correction: 0/4; significant mean return differences: 1/4. ML/MLP secondary comparisons: IC differences 0/8; return differences 0/8. Across all models x settings versus stock equal weight, significant positive return improvements: 0/18.

A weighting parameter must not be declared optimal because it has the highest value in this test period. Shortening the window or weighting exponentially both trade off adaptation to recent data against effective sample size; the current short window still keeps a 26-week validation and only 25 weeks for the initial fit, a design limitation. This is exploration on a known test period; choosing deployment parameters would need new unused data or nested validation.

All 6 settings pass the audits for holding budget, stock/sector caps, mature labels and purge; both uniform settings reproduce. The full CSVs, sub-period results, Sharpe-difference intervals and figures are in the [detailed experiment report](../results_ema_training/REPORT.md).
