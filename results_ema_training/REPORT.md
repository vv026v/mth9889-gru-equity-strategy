# Time-exponential weighting of training samples

Only training samples are exponentially weighted by date; validation and test scoring stay equally weighted. The prediction signal is not EMA-smoothed, and the stock holdings still use the original optimizer.

Fixed 1/3-year windows x uniform / 26-week half-life / 13-week half-life; 3 neural-network seeds per setting, 107 test weeks (full run).
For the other settings and limitations see the [experiment design](../docs/EMA_STUDY_PLAN.md).

## IC and trading results

|   history_weeks | weighting   | strategy    |   mean_rank_ic | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   |
|----------------:|:------------|:------------|---------------:|:-------|---------:|:---------------|:---------------|
|              52 | uniform     | ml_ensemble |      0.0319254 | 0.88%  |    0.113 | -40.62%        | 29.57%         |
|              52 | uniform     | mlp_ens     |      0.0346735 | 2.41%  |    0.169 | -39.57%        | 25.82%         |
|              52 | uniform     | gru_12w_ens |      0.0432648 | 4.93%  |    0.262 | -36.85%        | 17.04%         |
|              52 | half_26w    | ml_ensemble |      0.0279806 | 2.20%  |    0.161 | -39.45%        | 30.64%         |
|              52 | half_26w    | mlp_ens     |      0.0306612 | 1.43%  |    0.132 | -39.63%        | 27.43%         |
|              52 | half_26w    | gru_12w_ens |      0.0361983 | 2.84%  |    0.184 | -37.74%        | 16.59%         |
|              52 | half_13w    | ml_ensemble |      0.0257393 | 2.35%  |    0.167 | -39.45%        | 32.21%         |
|              52 | half_13w    | mlp_ens     |      0.0234862 | 2.65%  |    0.177 | -38.68%        | 27.71%         |
|              52 | half_13w    | gru_12w_ens |      0.0309045 | 3.76%  |    0.218 | -36.51%        | 17.62%         |
|             156 | uniform     | ml_ensemble |      0.031131  | 1.15%  |    0.121 | -39.80%        | 30.10%         |
|             156 | uniform     | mlp_ens     |      0.028474  | 3.21%  |    0.197 | -37.50%        | 27.12%         |
|             156 | uniform     | gru_12w_ens |      0.0214179 | 2.86%  |    0.182 | -36.22%        | 16.47%         |
|             156 | half_26w    | ml_ensemble |      0.0331606 | 1.97%  |    0.151 | -39.10%        | 30.58%         |
|             156 | half_26w    | mlp_ens     |      0.0347029 | 1.54%  |    0.135 | -39.15%        | 26.54%         |
|             156 | half_26w    | gru_12w_ens |      0.0346908 | 1.46%  |    0.137 | -40.14%        | 16.45%         |
|             156 | half_13w    | ml_ensemble |      0.0215765 | 1.87%  |    0.148 | -39.14%        | 31.22%         |
|             156 | half_13w    | mlp_ens     |      0.0229291 | 2.00%  |    0.151 | -37.95%        | 27.23%         |
|             156 | half_13w    | gru_12w_ens |      0.0290937 | 0.76%  |    0.11  | -39.76%        | 17.76%         |

## Weighted vs uniform with the same window

| variant               | model       |   mean_ic_difference |   ic_ci_low |   ic_ci_high |   ic_holm_p |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   mean_holm_p |
|:----------------------|:------------|---------------------:|------------:|-------------:|------------:|-------------------------:|--------------:|---------------:|--------------:|
| history_52w_half_26w  | ml_ensemble |              -0.0039 |     -0.0134 |       0.0063 |      1.0000 |                   0.0121 |       -0.0120 |         0.0407 |        1.0000 |
| history_52w_half_26w  | mlp_ens     |              -0.0040 |     -0.0115 |       0.0025 |      1.0000 |                  -0.0096 |       -0.0194 |        -0.0015 |        0.2919 |
| history_52w_half_26w  | gru_12w_ens |              -0.0071 |     -0.0138 |       0.0002 |      0.1599 |                  -0.0193 |       -0.0342 |        -0.0052 |        0.0400 |
| history_52w_half_13w  | ml_ensemble |              -0.0062 |     -0.0246 |       0.0121 |      1.0000 |                   0.0137 |       -0.0170 |         0.0481 |        1.0000 |
| history_52w_half_13w  | mlp_ens     |              -0.0112 |     -0.0257 |       0.0017 |      0.8836 |                   0.0016 |       -0.0181 |         0.0224 |        1.0000 |
| history_52w_half_13w  | gru_12w_ens |              -0.0124 |     -0.0239 |      -0.0002 |      0.1599 |                  -0.0113 |       -0.0319 |         0.0122 |        0.9295 |
| history_156w_half_26w | ml_ensemble |               0.0020 |     -0.0157 |       0.0211 |      1.0000 |                   0.0075 |       -0.0278 |         0.0397 |        1.0000 |
| history_156w_half_26w | mlp_ens     |               0.0062 |     -0.0083 |       0.0216 |      1.0000 |                  -0.0145 |       -0.0429 |         0.0097 |        1.0000 |
| history_156w_half_26w | gru_12w_ens |               0.0133 |     -0.0060 |       0.0334 |      0.3898 |                  -0.0092 |       -0.0625 |         0.0284 |        0.9575 |
| history_156w_half_13w | ml_ensemble |              -0.0096 |     -0.0363 |       0.0180 |      1.0000 |                   0.0067 |       -0.0365 |         0.0483 |        1.0000 |
| history_156w_half_13w | mlp_ens     |              -0.0055 |     -0.0242 |       0.0132 |      1.0000 |                  -0.0108 |       -0.0335 |         0.0111 |        1.0000 |
| history_156w_half_13w | gru_12w_ens |               0.0077 |     -0.0138 |       0.0285 |      0.5027 |                  -0.0166 |       -0.0655 |         0.0214 |        0.9575 |

The mean return difference is the weekly mean difference x 52, not a CAGR difference. The mean and the IC each get a within-family Holm correction; 4 comparisons for the GRU and 8 in total for ML/MLP. Sharpe differences and intervals are in comparisons_vs_uniform.csv; comparisons against stock equal weight are in comparisons_vs_equal_weight.csv.

## Before and after 2020

| variant               | period      | CAGR    |   Sharpe |   Weeks |
|:----------------------|:------------|:--------|---------:|--------:|
| history_52w_uniform   | before_2020 | 15.88%  |    0.831 |      61 |
| history_52w_uniform   | 2020        | -8.02%  |   -0.092 |      46 |
| history_52w_half_26w  | before_2020 | 13.96%  |    0.739 |      61 |
| history_52w_half_26w  | 2020        | -10.26% |   -0.156 |      46 |
| history_52w_half_13w  | before_2020 | 13.46%  |    0.713 |      61 |
| history_52w_half_13w  | 2020        | -7.83%  |   -0.085 |      46 |
| history_156w_uniform  | before_2020 | 11.71%  |    0.627 |      61 |
| history_156w_uniform  | 2020        | -7.82%  |   -0.092 |      46 |
| history_156w_half_26w | before_2020 | 13.82%  |    0.736 |      61 |
| history_156w_half_26w | 2020        | -12.88% |   -0.215 |      46 |
| history_156w_half_13w | before_2020 | 12.30%  |    0.651 |      61 |
| history_156w_half_13w | 2020        | -12.74% |   -0.216 |      46 |

## Limits of interpretation

IC and portfolio return may disagree; weighting may adapt to the recent period, but it may also shrink the effective sample and amplify noise. The half-lives were not tuned on test performance; all results come from the same already-seen test period and cannot be treated as new out-of-sample confirmation. Neural networks weight by training date, while traditional ML weights by stock-date sample; when the number of valid stocks changes, the units differ slightly.

![GRU comparison](ema_comparison.png)
