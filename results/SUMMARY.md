# MTH9889 project results at a glance (v2)

Question: can temporal information improve a systematic equity strategy? GRU alpha predictions compared with traditional models.

- Formal evaluation: 2018-11-05 to 2020-11-23, 107 weeks, 9 walk-forward refits.
- Main model (12-week GRU averaged over 3 seeds): Sharpe 0.205, CAGR 3.46%, max drawdown -35.84%.
- ML baseline: Sharpe 0.131; MLP (3 seeds): Sharpe 0.176.
- Equal-weight portfolio: Sharpe 0.422; minimum variance (no alpha): Sharpe 0.355; market: Sharpe 0.703.
- Annualized mean return difference of the GRU versus ML: +1.66%, Holm-adjusted p = 1.000.
- Annualized mean return difference of the GRU versus its minimum-variance portfolio: -2.99%, Holm-adjusted p = 0.912.
- v1 main model (single-seed 12-week GRU, uncalibrated alpha) has a Sharpe of 0.342.

## Main changes in v2

1. Alpha is calibrated as Grinold-Kahn (IC x residual volatility x z-score, with an IC prior of 0.05). In v1 a one-standard-deviation score meant about 150% a year of alpha, so the optimizer degenerated into "the top 50 stocks at 2% each" and the risk model barely mattered.
2. Equal-weight (1/N) and minimum-variance (zero alpha) benchmarks are added, with the same constraints, dates and costs as the models.
3. ElasticNet chooses its penalty by validation IC, so all-zero coefficients no longer occur; the ML ensemble averages standardized scores; undefined (NaN) IC values are no longer counted as negative.
4. Neural networks use a per-date correlation (IC) loss and stop early on validation IC; the main model averages 3 seeds; after the epoch count is chosen the model is retrained on all mature labels.
5. Win rate is now "the share of weeks beating the risk-free rate"; turnover counts only the weekly rebalancing (all costs are still charged).

Note: the v2 changes were designed after seeing the v1 test-period results, so the v1 versus v2 comparison is not a strict out-of-sample test. The v2 code and parameters were committed before the run, and the run was done once.

Limitations: the stock list has survivorship bias, the sectors are a static classification, and the short test period includes the 2020 shock. The results are not a promise of tradable returns.
