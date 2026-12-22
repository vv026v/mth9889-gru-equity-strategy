**All training and allocation combinations, plus the original main benchmarks**

| Training setting             | Allocation     | Model / benchmark   | IC     | CAGR   |   Sharpe | Max drawdown   | Avg turnover   |
|:---------------------|:---------|:------------|:-------|:-------|---------:|:-----------|:-----------|
| 1 year, uniform            | Original optimizer | ML          | 0.0319 | 0.88%  |    0.113 | -40.62%    | 29.57%     |
| 1 year, uniform            | Original optimizer | MLP         | 0.0347 | 2.41%  |    0.169 | -39.57%    | 25.82%     |
| 1 year, uniform            | Original optimizer | GRU         | 0.0433 | 4.93%  |    0.262 | -36.85%    | 17.04%     |
| 1 year, uniform            | Rank allocation | ML          | 0.0319 | 10.28% |    0.427 | -41.62%    | 25.34%     |
| 1 year, uniform            | Rank allocation | MLP         | 0.0347 | 8.57%  |    0.378 | -41.36%    | 21.55%     |
| 1 year, uniform            | Rank allocation | GRU         | 0.0433 | 10.46% |    0.437 | -39.95%    | 12.19%     |
| 1 year, uniform            | Score allocation | ML          | 0.0319 | 10.16% |    0.426 | -40.66%    | 14.49%     |
| 1 year, uniform            | Score allocation | MLP         | 0.0347 | 9.30%  |    0.401 | -40.31%    | 11.95%     |
| 1 year, uniform            | Score allocation | GRU         | 0.0433 | 10.27% |    0.432 | -39.60%    | 7.02%      |
| 3 years, uniform            | Original optimizer | ML          | 0.0311 | 1.15%  |    0.121 | -39.80%    | 30.10%     |
| 3 years, uniform            | Original optimizer | MLP         | 0.0285 | 3.21%  |    0.197 | -37.50%    | 27.12%     |
| 3 years, uniform            | Original optimizer | GRU         | 0.0214 | 2.86%  |    0.182 | -36.22%    | 16.47%     |
| 3 years, uniform            | Rank allocation | ML          | 0.0311 | 9.06%  |    0.393 | -40.93%    | 27.48%     |
| 3 years, uniform            | Rank allocation | MLP         | 0.0285 | 8.95%  |    0.392 | -40.24%    | 22.96%     |
| 3 years, uniform            | Rank allocation | GRU         | 0.0214 | 9.91%  |    0.423 | -38.99%    | 13.74%     |
| 3 years, uniform            | Score allocation | ML          | 0.0311 | 9.82%  |    0.417 | -40.08%    | 15.68%     |
| 3 years, uniform            | Score allocation | MLP         | 0.0285 | 9.55%  |    0.411 | -39.62%    | 13.24%     |
| 3 years, uniform            | Score allocation | GRU         | 0.0214 | 9.95%  |    0.423 | -39.06%    | 8.21%      |
| 5 years, uniform            | Original optimizer | ML          | 0.0239 | 4.25%  |    0.236 | -35.29%    | 26.83%     |
| 5 years, uniform            | Original optimizer | MLP         | 0.0142 | 4.55%  |    0.248 | -34.44%    | 26.38%     |
| 5 years, uniform            | Original optimizer | GRU         | 0.0154 | 5.05%  |    0.267 | -34.02%    | 19.83%     |
| 5 years, uniform            | Rank allocation | ML          | 0.0239 | 9.49%  |    0.415 | -38.70%    | 25.11%     |
| 5 years, uniform            | Rank allocation | MLP         | 0.0142 | 8.54%  |    0.388 | -36.54%    | 23.37%     |
| 5 years, uniform            | Rank allocation | GRU         | 0.0154 | 9.46%  |    0.417 | -37.34%    | 18.07%     |
| 5 years, uniform            | Score allocation | ML          | 0.0239 | 9.99%  |    0.429 | -38.71%    | 14.48%     |
| 5 years, uniform            | Score allocation | MLP         | 0.0142 | 9.60%  |    0.419 | -37.32%    | 12.90%     |
| 5 years, uniform            | Score allocation | GRU         | 0.0154 | 9.99%  |    0.431 | -37.93%    | 11.04%     |
| 3 years, EMA (26-week half-life) | Original optimizer | ML          | 0.0332 | 1.97%  |    0.151 | -39.10%    | 30.58%     |
| 3 years, EMA (26-week half-life) | Original optimizer | MLP         | 0.0347 | 1.54%  |    0.135 | -39.15%    | 26.54%     |
| 3 years, EMA (26-week half-life) | Original optimizer | GRU         | 0.0347 | 1.46%  |    0.137 | -40.14%    | 16.45%     |
| 3 years, EMA (26-week half-life) | Rank allocation | ML          | 0.0332 | 9.40%  |    0.403 | -40.87%    | 26.35%     |
| 3 years, EMA (26-week half-life) | Rank allocation | MLP         | 0.0347 | 8.40%  |    0.372 | -41.26%    | 22.79%     |
| 3 years, EMA (26-week half-life) | Rank allocation | GRU         | 0.0347 | 8.69%  |    0.379 | -42.09%    | 12.24%     |
| 3 years, EMA (26-week half-life) | Score allocation | ML          | 0.0332 | 9.18%  |    0.397 | -40.35%    | 14.91%     |
| 3 years, EMA (26-week half-life) | Score allocation | MLP         | 0.0347 | 9.24%  |    0.399 | -40.34%    | 12.89%     |
| 3 years, EMA (26-week half-life) | Score allocation | GRU         | 0.0347 | 9.42%  |    0.403 | -40.78%    | 7.18%      |
| Original main: 3 years          | Original optimizer | ML          | 0.0333 | 1.39%  |    0.131 | -40.15%    | 30.41%     |
| Original main: 3 years          | Original optimizer | MLP         | 0.0336 | 2.66%  |    0.176 | -37.60%    | 28.48%     |
| Original main: 3 years          | Original optimizer | GRU         | 0.0193 | 3.46%  |    0.205 | -35.84%    | 15.66%     |
| Common references             | —        | Equal weight        | —      | 9.93%  |    0.422 | -39.18%    | 2.78%      |
| Common references             | —        | Minimum variance    | —      | 7.11%  |    0.355 | -32.10%    | 8.06%      |
| Common references             | —        | Market reference    | —      | 17.45% |    0.703 | -33.86%    | —          |

The 36 new combinations use saved predictions on the same platform; the three original-main rows are the originally saved results. IC is the mean rank IC, and CAGR/Sharpe are after costs; the market row is the FF market reference, whose trading basis is not the same 100-stock portfolio. Average turnover is the weekly sum of absolute rebalancing weights, excluding the initial build and the final liquidation, though both are charged. Benchmark paths are consistent across the new experiments. The highest results are after-the-fact point estimates on a test period already seen, and do not reliably beat equal weight.
