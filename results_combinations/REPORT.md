**Training setting x allocation cross experiment: results and interpretation**

Same 107-week test period; 4 training settings x 3 allocation rules x ML/MLP/GRU, 36 learned strategies in total. Only the allocation is redone; predictions are not retrained. The settings were informed by earlier results, so this is an exploratory combination test, not confirmation on new data.

1-year uniform represents the earlier best IC; 5-year uniform the earlier slightly higher GRU Sharpe; 3-year with a 26-week half-life tests higher IC with lower returns; 3-year uniform is the same-environment control. The original optimizer, rank allocation and shifted-score allocation all keep full investment, a 2% single-stock cap, a 25% sector cap and 10 bps costs.

**All 12 GRU combinations**

| setting        | allocation   |   mean_rank_ic | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   |   EqualWeight Overlap |
|:---------------|:-------------|---------------:|:-------|---------:|:---------------|:---------------|----------------------:|
| 1 year, uniform      | Original optimizer     |      0.0432648 | 4.93%  |    0.262 | -36.85%        | 17.04%         |                 0.517 |
| 1 year, uniform      | Rank allocation     |      0.0432648 | 10.46% |    0.437 | -39.95%        | 12.19%         |                 0.754 |
| 1 year, uniform      | Score allocation     |      0.0432648 | 10.27% |    0.432 | -39.60%        | 7.02%          |                 0.865 |
| 3 years, uniform      | Original optimizer     |      0.0214179 | 2.86%  |    0.182 | -36.22%        | 16.47%         |                 0.515 |
| 3 years, uniform      | Rank allocation     |      0.0214179 | 9.91%  |    0.423 | -38.99%        | 13.74%         |                 0.754 |
| 3 years, uniform      | Score allocation     |      0.0214179 | 9.95%  |    0.423 | -39.06%        | 8.21%          |                 0.866 |
| 5 years, uniform      | Original optimizer     |      0.0154486 | 5.05%  |    0.267 | -34.02%        | 19.83%         |                 0.515 |
| 5 years, uniform      | Rank allocation     |      0.0154486 | 9.46%  |    0.417 | -37.34%        | 18.07%         |                 0.754 |
| 5 years, uniform      | Score allocation     |      0.0154486 | 9.99%  |    0.431 | -37.93%        | 11.04%         |                 0.867 |
| 3 years, 26-week half-life | Original optimizer     |      0.0346908 | 1.46%  |    0.137 | -40.14%        | 16.45%         |                 0.516 |
| 3 years, 26-week half-life | Rank allocation     |      0.0346908 | 8.69%  |    0.379 | -42.09%        | 12.24%         |                 0.754 |
| 3 years, 26-week half-life | Score allocation     |      0.0346908 | 9.42%  |    0.403 | -40.78%        | 7.18%          |                 0.865 |

**ML and MLP get the same configuration choices**

| setting        | allocation   | strategy    |   mean_rank_ic | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   |
|:---------------|:-------------|:------------|---------------:|:-------|---------:|:---------------|:---------------|
| 1 year, uniform      | Original optimizer     | ML ensemble |      0.0319254 | 0.88%  |    0.113 | -40.62%        | 29.57%         |
| 1 year, uniform      | Original optimizer     | MLP         |      0.0346735 | 2.41%  |    0.169 | -39.57%        | 25.82%         |
| 1 year, uniform      | Rank allocation     | ML ensemble |      0.0319254 | 10.28% |    0.427 | -41.62%        | 25.34%         |
| 1 year, uniform      | Rank allocation     | MLP         |      0.0346735 | 8.57%  |    0.378 | -41.36%        | 21.55%         |
| 1 year, uniform      | Score allocation     | ML ensemble |      0.0319254 | 10.16% |    0.426 | -40.66%        | 14.49%         |
| 1 year, uniform      | Score allocation     | MLP         |      0.0346735 | 9.30%  |    0.401 | -40.31%        | 11.95%         |
| 3 years, uniform      | Original optimizer     | ML ensemble |      0.031131  | 1.15%  |    0.121 | -39.80%        | 30.10%         |
| 3 years, uniform      | Original optimizer     | MLP         |      0.028474  | 3.21%  |    0.197 | -37.50%        | 27.12%         |
| 3 years, uniform      | Rank allocation     | ML ensemble |      0.031131  | 9.06%  |    0.393 | -40.93%        | 27.48%         |
| 3 years, uniform      | Rank allocation     | MLP         |      0.028474  | 8.95%  |    0.392 | -40.24%        | 22.96%         |
| 3 years, uniform      | Score allocation     | ML ensemble |      0.031131  | 9.82%  |    0.417 | -40.08%        | 15.68%         |
| 3 years, uniform      | Score allocation     | MLP         |      0.028474  | 9.55%  |    0.411 | -39.62%        | 13.24%         |
| 5 years, uniform      | Original optimizer     | ML ensemble |      0.0239111 | 4.25%  |    0.236 | -35.29%        | 26.83%         |
| 5 years, uniform      | Original optimizer     | MLP         |      0.014201  | 4.55%  |    0.248 | -34.44%        | 26.38%         |
| 5 years, uniform      | Rank allocation     | ML ensemble |      0.0239111 | 9.49%  |    0.415 | -38.70%        | 25.11%         |
| 5 years, uniform      | Rank allocation     | MLP         |      0.014201  | 8.54%  |    0.388 | -36.54%        | 23.37%         |
| 5 years, uniform      | Score allocation     | ML ensemble |      0.0239111 | 9.99%  |    0.429 | -38.71%        | 14.48%         |
| 5 years, uniform      | Score allocation     | MLP         |      0.014201  | 9.60%  |    0.419 | -37.32%        | 12.90%         |
| 3 years, 26-week half-life | Original optimizer     | ML ensemble |      0.0331606 | 1.97%  |    0.151 | -39.10%        | 30.58%         |
| 3 years, 26-week half-life | Original optimizer     | MLP         |      0.0347029 | 1.54%  |    0.135 | -39.15%        | 26.54%         |
| 3 years, 26-week half-life | Rank allocation     | ML ensemble |      0.0331606 | 9.40%  |    0.403 | -40.87%        | 26.35%         |
| 3 years, 26-week half-life | Rank allocation     | MLP         |      0.0347029 | 8.40%  |    0.372 | -41.26%        | 22.79%         |
| 3 years, 26-week half-life | Score allocation     | ML ensemble |      0.0331606 | 9.18%  |    0.397 | -40.35%        | 14.91%         |
| 3 years, 26-week half-life | Score allocation     | MLP         |      0.0347029 | 9.24%  |    0.399 | -40.34%        | 12.89%         |

**Highest-Sharpe configuration per model, descriptive only (chosen after the fact)**

| strategy    | setting   | allocation   | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   |
|:------------|:----------|:-------------|:-------|---------:|:---------------|:---------------|
| GRU 12w     | 1 year, uniform | Rank allocation     | 10.46% |    0.437 | -39.95%        | 12.19%         |
| ML ensemble | 5 years, uniform | Score allocation     | 9.99%  |    0.429 | -38.71%        | 14.48%         |
| MLP         | 5 years, uniform | Score allocation     | 9.60%  |    0.419 | -37.32%        | 12.90%         |

Equal weight: Sharpe 0.422, CAGR 9.93%; zero-alpha minimum variance: Sharpe 0.355, CAGR 7.11%. The team main run has ML/MLP Sharpe 0.131/0.176; the extra same-platform 3-year control gives 0.121/0.197, so environment differences must not be counted as training gains.

**Each GRU combination vs fixed benchmarks**

| setting    | allocation                 | baseline     |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   holm_p_value |
|:-----------|:---------------------------|:-------------|-------------------------:|--------------:|---------------:|---------------:|
| 1y_uniform | mean_variance              | equal_weight |                  -0.0562 |       -0.1402 |         0.0176 |         1.0000 |
| 1y_uniform | mean_variance              | main_ml      |                   0.0327 |       -0.0123 |         0.0804 |         0.6297 |
| 1y_uniform | mean_variance              | main_mlp     |                   0.0224 |       -0.0151 |         0.0574 |         0.8776 |
| 1y_uniform | mean_variance              | local_3y_ml  |                   0.0355 |       -0.0060 |         0.0800 |         0.4258 |
| 1y_uniform | mean_variance              | local_3y_mlp |                   0.0173 |       -0.0188 |         0.0525 |         1.0000 |
| 1y_uniform | rank_proportional          | equal_weight |                   0.0066 |       -0.0338 |         0.0456 |         1.0000 |
| 1y_uniform | rank_proportional          | main_ml      |                   0.0956 |        0.0217 |         0.1806 |         0.1799 |
| 1y_uniform | rank_proportional          | main_mlp     |                   0.0852 |        0.0041 |         0.1772 |         0.4238 |
| 1y_uniform | rank_proportional          | local_3y_ml  |                   0.0984 |        0.0266 |         0.1800 |         0.1079 |
| 1y_uniform | rank_proportional          | local_3y_mlp |                   0.0802 |       -0.0008 |         0.1722 |         0.5677 |
| 1y_uniform | shifted_score_proportional | equal_weight |                   0.0040 |       -0.0197 |         0.0275 |         1.0000 |
| 1y_uniform | shifted_score_proportional | main_ml      |                   0.0930 |        0.0266 |         0.1690 |         0.1429 |
| 1y_uniform | shifted_score_proportional | main_mlp     |                   0.0826 |        0.0107 |         0.1644 |         0.3198 |
| 1y_uniform | shifted_score_proportional | local_3y_ml  |                   0.0958 |        0.0320 |         0.1690 |         0.0880 |
| 1y_uniform | shifted_score_proportional | local_3y_mlp |                   0.0775 |        0.0047 |         0.1591 |         0.4648 |
| 3y_uniform | mean_variance              | equal_weight |                  -0.0774 |       -0.1587 |        -0.0057 |         0.5057 |
| 3y_uniform | mean_variance              | main_ml      |                   0.0115 |       -0.0326 |         0.0641 |         1.0000 |
| 3y_uniform | mean_variance              | main_mlp     |                   0.0012 |       -0.0327 |         0.0389 |         1.0000 |
| 3y_uniform | mean_variance              | local_3y_ml  |                   0.0143 |       -0.0251 |         0.0621 |         1.0000 |
| 3y_uniform | mean_variance              | local_3y_mlp |                  -0.0039 |       -0.0385 |         0.0336 |         1.0000 |
| 3y_uniform | rank_proportional          | equal_weight |                  -0.0002 |       -0.0354 |         0.0409 |         1.0000 |
| 3y_uniform | rank_proportional          | main_ml      |                   0.0888 |        0.0168 |         0.1736 |         0.1799 |
| 3y_uniform | rank_proportional          | main_mlp     |                   0.0784 |        0.0054 |         0.1683 |         0.4238 |
| 3y_uniform | rank_proportional          | local_3y_ml  |                   0.0916 |        0.0222 |         0.1724 |         0.1289 |
| 3y_uniform | rank_proportional          | local_3y_mlp |                   0.0733 |       -0.0012 |         0.1633 |         0.5947 |
| 3y_uniform | shifted_score_proportional | equal_weight |                  -0.0000 |       -0.0204 |         0.0231 |         1.0000 |
| 3y_uniform | shifted_score_proportional | main_ml      |                   0.0889 |        0.0256 |         0.1646 |         0.1429 |
| 3y_uniform | shifted_score_proportional | main_mlp     |                   0.0786 |        0.0129 |         0.1569 |         0.3198 |
| 3y_uniform | shifted_score_proportional | local_3y_ml  |                   0.0917 |        0.0308 |         0.1639 |         0.0900 |
| 3y_uniform | shifted_score_proportional | local_3y_mlp |                   0.0735 |        0.0061 |         0.1523 |         0.4723 |
| 5y_uniform | mean_variance              | equal_weight |                  -0.0587 |       -0.1493 |         0.0357 |         1.0000 |
| 5y_uniform | mean_variance              | main_ml      |                   0.0302 |       -0.0357 |         0.1227 |         1.0000 |
| 5y_uniform | mean_variance              | main_mlp     |                   0.0199 |       -0.0301 |         0.0782 |         1.0000 |
| 5y_uniform | mean_variance              | local_3y_ml  |                   0.0330 |       -0.0296 |         0.1231 |         1.0000 |
| 5y_uniform | mean_variance              | local_3y_mlp |                   0.0148 |       -0.0381 |         0.0762 |         1.0000 |
| 5y_uniform | rank_proportional          | equal_weight |                  -0.0096 |       -0.0523 |         0.0321 |         1.0000 |
| 5y_uniform | rank_proportional          | main_ml      |                   0.0794 |        0.0166 |         0.1535 |         0.1799 |
| 5y_uniform | rank_proportional          | main_mlp     |                   0.0690 |        0.0195 |         0.1292 |         0.2034 |
| 5y_uniform | rank_proportional          | local_3y_ml  |                   0.0822 |        0.0231 |         0.1515 |         0.1079 |
| 5y_uniform | rank_proportional          | local_3y_mlp |                   0.0639 |        0.0127 |         0.1256 |         0.3133 |
| 5y_uniform | shifted_score_proportional | equal_weight |                  -0.0030 |       -0.0296 |         0.0214 |         1.0000 |
| 5y_uniform | shifted_score_proportional | main_ml      |                   0.0860 |        0.0273 |         0.1547 |         0.1319 |
| 5y_uniform | shifted_score_proportional | main_mlp     |                   0.0756 |        0.0245 |         0.1354 |         0.0900 |
| 5y_uniform | shifted_score_proportional | local_3y_ml  |                   0.0888 |        0.0335 |         0.1526 |         0.0780 |
| 5y_uniform | shifted_score_proportional | local_3y_mlp |                   0.0705 |        0.0175 |         0.1311 |         0.1679 |
| 3y_half26w | mean_variance              | equal_weight |                  -0.0866 |       -0.1677 |        -0.0162 |         0.3598 |
| 3y_half26w | mean_variance              | main_ml      |                   0.0023 |       -0.0286 |         0.0309 |         1.0000 |
| 3y_half26w | mean_variance              | main_mlp     |                  -0.0080 |       -0.0600 |         0.0354 |         1.0000 |
| 3y_half26w | mean_variance              | local_3y_ml  |                   0.0051 |       -0.0249 |         0.0322 |         1.0000 |
| 3y_half26w | mean_variance              | local_3y_mlp |                  -0.0131 |       -0.0647 |         0.0319 |         1.0000 |
| 3y_half26w | rank_proportional          | equal_weight |                  -0.0062 |       -0.0606 |         0.0402 |         1.0000 |
| 3y_half26w | rank_proportional          | main_ml      |                   0.0828 |        0.0019 |         0.1718 |         0.2849 |
| 3y_half26w | rank_proportional          | main_mlp     |                   0.0725 |       -0.0222 |         0.1740 |         0.7071 |
| 3y_half26w | rank_proportional          | local_3y_ml  |                   0.0856 |        0.0065 |         0.1725 |         0.2274 |
| 3y_half26w | rank_proportional          | local_3y_mlp |                   0.0674 |       -0.0288 |         0.1689 |         0.9045 |
| 3y_half26w | shifted_score_proportional | equal_weight |                  -0.0020 |       -0.0337 |         0.0265 |         1.0000 |
| 3y_half26w | shifted_score_proportional | main_ml      |                   0.0870 |        0.0189 |         0.1663 |         0.1799 |
| 3y_half26w | shifted_score_proportional | main_mlp     |                   0.0767 |       -0.0018 |         0.1638 |         0.4238 |
| 3y_half26w | shifted_score_proportional | local_3y_ml  |                   0.0898 |        0.0246 |         0.1642 |         0.1034 |
| 3y_half26w | shifted_score_proportional | local_3y_mlp |                   0.0716 |       -0.0080 |         0.1595 |         0.5947 |

Mean differences and intervals are annualized decimals (0.01 = 1 percentage point), not CAGR differences. Holm over 12 comparisons per fixed benchmark; both the saved main-run benchmark and the locally retrained benchmark are reported.

**GRU vs ML/MLP with the same training and allocation**

| setting    | allocation                 | baseline    |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   holm_p_value |
|:-----------|:---------------------------|:------------|-------------------------:|--------------:|---------------:|---------------:|
| 1y_uniform | mean_variance              | ml_ensemble |                   0.0370 |       -0.0055 |         0.0884 |         1.0000 |
| 1y_uniform | mean_variance              | mlp_ens     |                   0.0229 |       -0.0196 |         0.0647 |         1.0000 |
| 1y_uniform | rank_proportional          | ml_ensemble |                  -0.0004 |       -0.0364 |         0.0313 |         1.0000 |
| 1y_uniform | rank_proportional          | mlp_ens     |                   0.0167 |       -0.0099 |         0.0428 |         1.0000 |
| 1y_uniform | shifted_score_proportional | ml_ensemble |                  -0.0004 |       -0.0234 |         0.0204 |         1.0000 |
| 1y_uniform | shifted_score_proportional | mlp_ens     |                   0.0085 |       -0.0075 |         0.0241 |         1.0000 |
| 3y_uniform | mean_variance              | ml_ensemble |                   0.0143 |       -0.0251 |         0.0621 |         1.0000 |
| 3y_uniform | mean_variance              | mlp_ens     |                  -0.0039 |       -0.0385 |         0.0336 |         1.0000 |
| 3y_uniform | rank_proportional          | ml_ensemble |                   0.0054 |       -0.0299 |         0.0382 |         1.0000 |
| 3y_uniform | rank_proportional          | mlp_ens     |                   0.0087 |       -0.0197 |         0.0353 |         1.0000 |
| 3y_uniform | shifted_score_proportional | ml_ensemble |                  -0.0002 |       -0.0205 |         0.0181 |         1.0000 |
| 3y_uniform | shifted_score_proportional | mlp_ens     |                   0.0036 |       -0.0117 |         0.0177 |         1.0000 |
| 5y_uniform | mean_variance              | ml_ensemble |                   0.0076 |       -0.0242 |         0.0437 |         1.0000 |
| 5y_uniform | mean_variance              | mlp_ens     |                   0.0050 |       -0.0250 |         0.0353 |         1.0000 |
| 5y_uniform | rank_proportional          | ml_ensemble |                  -0.0019 |       -0.0282 |         0.0270 |         1.0000 |
| 5y_uniform | rank_proportional          | mlp_ens     |                   0.0098 |       -0.0173 |         0.0394 |         1.0000 |
| 5y_uniform | shifted_score_proportional | ml_ensemble |                  -0.0010 |       -0.0160 |         0.0144 |         1.0000 |
| 5y_uniform | shifted_score_proportional | mlp_ens     |                   0.0043 |       -0.0103 |         0.0204 |         1.0000 |
| 3y_half26w | mean_variance              | ml_ensemble |                  -0.0024 |       -0.0335 |         0.0293 |         1.0000 |
| 3y_half26w | mean_variance              | mlp_ens     |                   0.0014 |       -0.0369 |         0.0384 |         1.0000 |
| 3y_half26w | rank_proportional          | ml_ensemble |                  -0.0037 |       -0.0311 |         0.0237 |         1.0000 |
| 3y_half26w | rank_proportional          | mlp_ens     |                   0.0051 |       -0.0183 |         0.0286 |         1.0000 |
| 3y_half26w | shifted_score_proportional | ml_ensemble |                   0.0037 |       -0.0138 |         0.0220 |         1.0000 |
| 3y_half26w | shifted_score_proportional | mlp_ens     |                   0.0029 |       -0.0100 |         0.0163 |         1.0000 |

These 24 comparisons are Holm-adjusted together, to separate the GRU advantage from the shared allocation improvement.

**Allocation effect: the same GRU predictions vs the original optimizer**

| setting    | allocation                 |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   holm_p_value |
|:-----------|:---------------------------|-------------------------:|--------------:|---------------:|---------------:|
| 1y_uniform | rank_proportional          |                   0.0628 |       -0.0212 |         0.1601 |         0.5757 |
| 1y_uniform | shifted_score_proportional |                   0.0602 |       -0.0169 |         0.1521 |         0.5757 |
| 3y_uniform | rank_proportional          |                   0.0772 |       -0.0037 |         0.1668 |         0.4828 |
| 3y_uniform | shifted_score_proportional |                   0.0774 |        0.0033 |         0.1604 |         0.3813 |
| 5y_uniform | rank_proportional          |                   0.0491 |       -0.0197 |         0.1213 |         0.5757 |
| 5y_uniform | shifted_score_proportional |                   0.0557 |       -0.0202 |         0.1302 |         0.5757 |
| 3y_half26w | rank_proportional          |                   0.0805 |       -0.0043 |         0.1765 |         0.4828 |
| 3y_half26w | shifted_score_proportional |                   0.0847 |        0.0101 |         0.1708 |         0.3038 |

**Training effect: vs the 3-year uniform GRU under the same allocation**

| setting    | allocation                 |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   holm_p_value |
|:-----------|:---------------------------|-------------------------:|--------------:|---------------:|---------------:|
| 1y_uniform | mean_variance              |                   0.0212 |       -0.0071 |         0.0510 |         1.0000 |
| 1y_uniform | rank_proportional          |                   0.0068 |       -0.0170 |         0.0307 |         1.0000 |
| 1y_uniform | shifted_score_proportional |                   0.0040 |       -0.0100 |         0.0182 |         1.0000 |
| 5y_uniform | mean_variance              |                   0.0187 |       -0.0232 |         0.0680 |         1.0000 |
| 5y_uniform | rank_proportional          |                  -0.0094 |       -0.0515 |         0.0326 |         1.0000 |
| 5y_uniform | shifted_score_proportional |                  -0.0030 |       -0.0287 |         0.0226 |         1.0000 |
| 3y_half26w | mean_variance              |                  -0.0092 |       -0.0625 |         0.0284 |         1.0000 |
| 3y_half26w | rank_proportional          |                  -0.0060 |       -0.0415 |         0.0260 |         1.0000 |
| 3y_half26w | shifted_score_proportional |                  -0.0019 |       -0.0219 |         0.0156 |         1.0000 |

Holm is applied separately to the 8 allocation effects and the 9 training effects, with an 8-week block bootstrap and 2,000 draws. Sharpe-difference intervals are in the corresponding CSV. Correction cannot remove the selection bias from choosing these settings after seeing test results.

**How to present the conclusion**

The highest-Sharpe GRU combination is 1 year, uniform + Rank allocation: Sharpe 0.437, CAGR 10.46%, max drawdown -39.95%. This is only the highest point estimate among 12.

Of the 12 GRU combinations, 5 have a Sharpe above equal weight; 0 have a positive mean-return difference versus equal weight that is significant after Holm correction. Among the 24 same-configuration comparisons with ML/MLP, 0 show a significant positive mean-return advantage.

Changing the allocation leaves the IC exactly unchanged. If simple allocation raises Sharpe and holdings are close to equal weight, the improvement may come mostly from removing the original configuration's unfavorable tilts; the near-equal-weight market return should not be credited entirely to predictive ability. If changing the training setting helps little while ML/MLP also improve under the same allocation, one cannot claim that only the GRU or a particular training window works.

**Before and after 2020 (GRU)**

| setting        | allocation   | period      | CAGR    |   Sharpe |   Weeks |
|:---------------|:-------------|:------------|:--------|---------:|--------:|
| 1 year, uniform      | Original optimizer     | before_2020 | 15.88%  |    0.831 |      61 |
| 1 year, uniform      | Original optimizer     | 2020        | -8.02%  |   -0.092 |      46 |
| 1 year, uniform      | Rank allocation     | before_2020 | 14.20%  |    0.712 |      61 |
| 1 year, uniform      | Rank allocation     | 2020        | 5.70%   |    0.326 |      46 |
| 1 year, uniform      | Score allocation     | before_2020 | 13.62%  |    0.683 |      61 |
| 1 year, uniform      | Score allocation     | 2020        | 5.97%   |    0.331 |      46 |
| 3 years, uniform      | Original optimizer     | before_2020 | 11.71%  |    0.627 |      61 |
| 3 years, uniform      | Original optimizer     | 2020        | -7.82%  |   -0.092 |      46 |
| 3 years, uniform      | Rank allocation     | before_2020 | 11.81%  |    0.595 |      61 |
| 3 years, uniform      | Rank allocation     | 2020        | 7.45%   |    0.366 |      46 |
| 3 years, uniform      | Score allocation     | before_2020 | 12.64%  |    0.636 |      61 |
| 3 years, uniform      | Score allocation     | 2020        | 6.48%   |    0.342 |      46 |
| 5 years, uniform      | Original optimizer     | before_2020 | 8.96%   |    0.487 |      61 |
| 5 years, uniform      | Original optimizer     | 2020        | 0.09%   |    0.148 |      46 |
| 5 years, uniform      | Rank allocation     | before_2020 | 11.42%  |    0.593 |      61 |
| 5 years, uniform      | Rank allocation     | 2020        | 6.90%   |    0.351 |      46 |
| 5 years, uniform      | Score allocation     | before_2020 | 12.48%  |    0.64  |      61 |
| 5 years, uniform      | Score allocation     | 2020        | 6.77%   |    0.348 |      46 |
| 3 years, 26-week half-life | Original optimizer     | before_2020 | 13.82%  |    0.736 |      61 |
| 3 years, 26-week half-life | Original optimizer     | 2020        | -12.88% |   -0.215 |      46 |
| 3 years, 26-week half-life | Rank allocation     | before_2020 | 13.23%  |    0.664 |      61 |
| 3 years, 26-week half-life | Rank allocation     | 2020        | 2.96%   |    0.268 |      46 |
| 3 years, 26-week half-life | Score allocation     | before_2020 | 13.43%  |    0.674 |      61 |
| 3 years, 26-week half-life | Score allocation     | 2020        | 4.31%   |    0.294 |      46 |

**Validation**

All 36 learned strategies and the shared benchmarks pass assertions for full investment, caps, 107 return periods, common valid stocks and benchmark paths; weekly return differences against the four saved original-optimizer results are below 1e-9. Predictions come from the audited training-window and EMA experiments.

![Sharpe grid](combination_sharpe.png)

Reproduce with `python scripts/run_combination_study.py`. Design: see [COMBINATION_STUDY_PLAN](../docs/COMBINATION_STUDY_PLAN.md).
