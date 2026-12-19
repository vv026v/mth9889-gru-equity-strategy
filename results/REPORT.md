# MTH9889: Does temporal information improve systematic equity allocation? (v2)

## Summary

- **Primary model** (GRU 12w, 3-seed): net Sharpe **0.205**, CAGR **3.46%**, max drawdown -35.84%. Against the ML baseline (Sharpe 0.131) the annualized mean-return difference is +1.66% (95% CI -3.06% to +7.14%, Holm p = 1.000).
- **Best learned signal by point estimate:** GRU 12w, 3-seed (Sharpe 0.205). Planned model-vs-ML tests significant after Holm: none.
- **Naive benchmarks:** equal weight Sharpe 0.422 (CAGR 9.93%); zero-alpha minimum variance 0.355 (CAGR 7.11%); market 0.703 (CAGR 17.45%). Learned signals with a higher Sharpe than equal weight: none.
- **Does a signal add value over its own no-signal portfolio?** Signals whose mean-return gain over minimum variance is significant after Holm: none.
- **The universe, not the model, drives most of the gap to the market:** equal weighting the same 100 stocks trails the market by 7.5% CAGR per year.
- **Where it went wrong — 2020:** before 2020 the primary GRU's Sharpe was 0.65 versus 0.65 for equal weight; in 2020 it was -0.07 versus 0.33. Every learned signal had a negative 2020 Sharpe.
- **v1 → v2:** the v1 primary (single-seed 12-week GRU, uncalibrated alpha) had Sharpe 0.342 and held ~50 names at the 2% cap every week. See *Attribution* for how much of the change comes from signals versus portfolio construction.

The test covers **107 weekly holding periods** from execution on **2018-11-05**
to liquidation on **2020-11-23**, with **9 walk-forward refits**. All results are
after 10 bps per unit of traded notional. A two-year, crisis-heavy sample cannot establish a persistent
edge: treat every point estimate together with its interval.

## What changed from v1 and why

v1 (the `main` branch) was a careful leakage-aware pipeline, but a review of its outputs found that
several design choices kept the experiment from separating the models. v2 keeps the data, universe,
features, label, timing rules, risk model, constraints and costs, and changes only the items below.

| # | v1 issue (from review of the v1 run) | Evidence in v1 outputs | v2 change |
|---|---|---|---|
| 1 | Optimizer saturated: mean-variance collapsed to "top ~50 names at the 2% cap" | 49% of weights at the cap, 49% at zero, ~2% in between; a 1σ score implied ~150%/yr alpha, so risk terms were negligible | Grinold–Kahn scaling: alpha = IC × residual vol × z with a fixed prior **IC = 0.05**; sensitivity at 0.02 / 0.10 / v1 scaling |
| 2 | No naive benchmark; every strategy trailed the market by 5–11%/yr | Only the FF market factor was reported | **Equal-weight (1/N)** and **zero-alpha minimum-variance** portfolios with identical caps, dates and costs; test family B (signal vs its own no-signal portfolio) |
| 3 | ElasticNet predicted a constant in 5 of 9 refits | Validation MSE exactly 1.000 at the strongest penalty; 55 of 107 weeks had undefined IC | Penalty chosen by **validation rank IC**; an all-zero fit can never be selected; ensemble averages **standardized** member scores |
| 4 | IC summary bug | Undefined ICs were counted as negative (ElasticNet "positive IC fraction" 0.25 instead of 0.52) | Undefined IC dates are counted separately; IC t-statistic reported |
| 5 | Neural nets barely trained; early stopping chased noise | Median validation MSE ≈ 1.000 (= predicting zero); best epoch jumped 1↔20 | **Within-date correlation (IC) loss** on whole signal dates (8 dates per batch); early stopping on validation IC |
| 6 | Large seed sensitivity (Sharpe 0.23–0.34 across seeds) | Primary was a single seed | Primary = **3-seed ensemble** (seeds fixed in v1: 42 / 7 / 2026); MLP control is also a 3-seed ensemble |
| 7 | Most recent 26 weeks used only for validation | Models always ≥ 6 months stale | After selection, **refit on all matured labels** with the selected epoch count / penalty; audited in `timing_audit.csv` |
| 8 | Win rate vs 0 and turnover inflated by build/liquidation | — | Win rate = weeks beating cash; turnover = weekly rebalancing only (all trades still charged) |
| 9 | Feature names implied daily windows | `rsi_14`, `dist_ma_50` on weekly bars | Renamed `rsi_14w`, `dist_ma_50w`, … (same values) |
| 10 | CI workflow pushed to `main` from any branch | `git push origin HEAD:main` | Pushes to the branch that triggered the run |

**Caveat on the v1 → v2 comparison.** The v2 changes were designed after the v1 test-period results were
known, so v1 versus v2 is *not* a clean out-of-sample comparison. Two safeguards limit this: every v2 change
targets a mechanism visible in v1 diagnostics (saturated weights, constant predictions, flat validation
loss), not a performance number; and the v2 code and configuration (including the IC prior, ensembles and
primary model) were committed before the v2 experiment was run, then run once.

## Data, universe and timing (unchanged from v1)

- Course data: adjusted prices and volume, static sectors, daily Fama–French five factors.
- Universe: top 100 names by **2013** average share volume (180+ observations), frozen; all evaluation is
  2018-11 to 2020-11. The supplied list is today's constituents, so **survivorship bias remains**.
- Signal Friday close → trade at the next trading day's close → hold one week.
- Target: next holding-period return minus RF and signal-time FF5 betas × realized factor returns,
  z-scored within date. A label enters training only after its exit date has passed.
- 21 features (momentum 4/12/26/52w, reversal 1/2w, volatility 4/12/26w, vol ratio, autocorrelation,
  RSI 14w, Bollinger 20w, MACD, MA distance 10/50w, FF5 betas), z-scored within date.

## Models and training (v2)

- **ML baseline:** ElasticNet (penalty by validation IC) + random forest (64 trees, depth 6) + XGBoost
  (80 trees, depth 3), averaged as standardized scores.
- **MLP control:** 21 current features → 16 ReLU units → 1, three seeds, averaged.
- **GRU (primary):** 12 weekly feature vectors → 16-unit GRU → dropout 0.1 → linear; three seeds
  (42 / 7 / 2026), averaged. Window ablation at 4 and 26 weeks (seed 42).
- **Loss:** negative mean within-date Pearson correlation (an IC loss), on minibatches of
  8 whole signal dates. Only within-date ranking reaches the portfolio, so level
  and scale errors that dominate pooled MSE are irrelevant.
- **Validation:** latest 156 matured weeks; the last 26
  validate with a purge gap; AdamW (lr 0.001, wd 0.001), clip 1,
  ≤ 20 epochs, patience 4 on validation IC.
- **Final fit:** each model is refit on all matured labels using the selected epoch count / penalty,
  then frozen for 13 weeks.

Validation IC across refits (neural nets): median 0.0365, range
-0.0594 to 0.0884; selected epochs range
1–20. ElasticNet penalties chosen:
0.01, 0.0001, 0.0001, 0.01, 0.01, 0.0001, 0.0001, 0.0001, 0.001 (all with non-zero coefficients).

![Learning curve](learning_curve.png)

## Portfolio construction and benchmarks

One convex problem for every signal: maximize α'w − (5.0/2)·w'Σw −
0.1·‖w‖², long-only, fully invested, ≤ 2% per stock and
≤ 25% per sector. Σ is Ledoit–Wolf on the latest 52 weekly returns, annualized.
α = IC × σ × z × 52 with IC = 0.05, σ the median cross-sectional weekly residual volatility of
the training window and z the clipped (±3) within-date score. Benchmarks use the same dates, caps and costs:
**equal weight** (1/N) and **minimum variance** (the same optimizer with α = 0). Turnover is measured against
drifted weights; initial and final trades are charged.

## Out-of-sample performance

|                           | CAGR   |   Sharpe |   Sortino | Max Drawdown   |   Calmar | Win Rate   | Avg Turnover   | Names Held   | MinVar Overlap   |
|:--------------------------|:-------|---------:|----------:|:---------------|---------:|:-----------|:---------------|:-------------|:-----------------|
| ML ensemble (baseline)    | 1.39%  |    0.131 |     0.172 | -40.15%        |    0.035 | 58.88%     | 30.41%         | 53.5         | 74%              |
| MLP, 3-seed               | 2.66%  |    0.176 |     0.233 | -37.60%        |    0.071 | 60.75%     | 28.48%         | 53.3         | 73%              |
| GRU 12w, 3-seed (primary) | 3.46%  |    0.205 |     0.277 | -35.84%        |    0.096 | 59.81%     | 15.66%         | 52.9         | 73%              |
| GRU + ML blend            | 1.39%  |    0.126 |     0.166 | -37.89%        |    0.037 | 58.88%     | 23.53%         | 53.1         | 74%              |
| Equal weight (1/N)        | 9.93%  |    0.422 |     0.605 | -39.18%        |    0.253 | 63.55%     | 2.78%          | 100.0        | 53%              |
| Min variance (no alpha)   | 7.11%  |    0.355 |     0.49  | -32.10%        |    0.222 | 60.75%     | 8.06%          | 56.6         | 100%             |
| Market (FF)               | 17.45% |    0.703 |     1.001 | -33.86%        |    0.515 | 63.55%     | 0.00%          |              |                  |

Robustness variants (single seeds, window ablation):

|                  | CAGR   |   Sharpe |   Sortino | Max Drawdown   |   Calmar | Win Rate   | Avg Turnover   |   Names Held | MinVar Overlap   |
|:-----------------|:-------|---------:|----------:|:---------------|---------:|:-----------|:---------------|-------------:|:-----------------|
| mlp_seed42       | 4.55%  |    0.247 |     0.338 | -35.50%        |    0.128 | 60.75%     | 30.76%         |         53.2 | 74%              |
| gru_4w_seed42    | 4.60%  |    0.249 |     0.342 | -33.36%        |    0.138 | 57.94%     | 19.60%         |         53.1 | 76%              |
| gru_12w_seed42   | 4.75%  |    0.255 |     0.35  | -33.21%        |    0.143 | 57.94%     | 18.52%         |         53   | 76%              |
| gru_26w_seed42   | 4.98%  |    0.264 |     0.363 | -33.20%        |    0.15  | 57.94%     | 18.74%         |         53   | 76%              |
| gru_12w_seed7    | 2.30%  |    0.161 |     0.215 | -37.54%        |    0.061 | 59.81%     | 16.24%         |         53   | 73%              |
| gru_12w_seed2026 | 2.86%  |    0.187 |     0.25  | -38.08%        |    0.075 | 57.94%     | 21.18%         |         53.2 | 67%              |

Sharpe uses weekly excess returns × √52. Win rate is the share of weeks beating cash. Avg turnover is weekly
rebalancing turnover (initial build and terminal sale excluded from the average but charged in returns).
Names held counts positions above zero; MinVar overlap is the average weekly Σ min(wᵢ, wᵢᴹⱽ) with the
zero-alpha minimum-variance portfolio (100% = identical holdings).

![Equity and drawdown](equity_drawdown.png)

![Relative to equal weight](relative_to_equal_weight.png)

## Prediction quality

|                           |   mean_rank_ic |   ic_std |   ic_t_stat |   positive_ic_fraction |   ic_dates |   undefined_ic_dates |
|:--------------------------|---------------:|---------:|------------:|-----------------------:|-----------:|---------------------:|
| elasticnet                |         0.0362 |   0.1794 |      2.0876 |                 0.5607 |        107 |                    0 |
| random_forest             |         0.0278 |   0.1532 |      1.8762 |                 0.5514 |        107 |                    0 |
| xgboost                   |         0.024  |   0.1521 |      1.6321 |                 0.5701 |        107 |                    0 |
| ML ensemble (baseline)    |         0.0333 |   0.1723 |      1.9997 |                 0.5888 |        107 |                    0 |
| mlp_seed42                |         0.0396 |   0.1809 |      2.2656 |                 0.6168 |        107 |                    0 |
| mlp_seed7                 |         0.0341 |   0.1753 |      2.0104 |                 0.5888 |        107 |                    0 |
| mlp_seed2026              |         0.0125 |   0.179  |      0.7242 |                 0.5234 |        107 |                    0 |
| gru_4w_seed42             |         0.0196 |   0.1966 |      1.0339 |                 0.514  |        107 |                    0 |
| gru_12w_seed42            |         0.0209 |   0.1927 |      1.1213 |                 0.4953 |        107 |                    0 |
| gru_26w_seed42            |         0.0191 |   0.1916 |      1.029  |                 0.486  |        107 |                    0 |
| gru_12w_seed7             |         0.0128 |   0.1876 |      0.7059 |                 0.5514 |        107 |                    0 |
| gru_12w_seed2026          |         0.0187 |   0.173  |      1.1167 |                 0.4673 |        107 |                    0 |
| MLP, 3-seed               |         0.0336 |   0.196  |      1.7738 |                 0.5794 |        107 |                    0 |
| GRU 12w, 3-seed (primary) |         0.0193 |   0.1949 |      1.0254 |                 0.4766 |        107 |                    0 |
| GRU + ML blend            |         0.0282 |   0.194  |      1.5046 |                 0.5421 |        107 |                    0 |

Rank IC is the within-date Spearman correlation between score and the realized factor-adjusted label. With
~100 stocks per date, a single week's IC has a standard error of about 0.10, so only the t-statistic across
weeks is informative.

![Ablations](ablations.png)

## Attribution: signals versus portfolio construction

Each cell re-trades one set of saved scores through one portfolio rule; everything else is identical.
"v1 signals" are the scores from the original run (`results/v1_original_spec`); for the ML and MLP
rows the v1 scores are the single-seed v1 versions of those models.

|                           |   v1 signals / v1 portfolio |   v1 signals / v2 portfolio |   v2 signals / v1 portfolio |   v2 signals / v2 portfolio |
|:--------------------------|----------------------------:|----------------------------:|----------------------------:|----------------------------:|
| ML ensemble (baseline)    |                       0.264 |                       0.192 |                       0.358 |                       0.131 |
| MLP, 3-seed               |                       0.475 |                       0.307 |                       0.369 |                       0.176 |
| GRU 12w, 3-seed (primary) |                       0.341 |                       0.225 |                       0.37  |                       0.205 |

![Attribution](attribution.png)

Reading across a row isolates the portfolio change; reading down a portfolio column isolates the
signal-training change. Averaged over the three models, switching from v1's uncalibrated alpha to the
IC-scaled alpha changes net Sharpe by **-0.157**, and switching from v1 to v2 signal training
changes it by **-0.033**. The calibrated portfolio is the methodologically sound rule (it lets the
risk model act and does not assume a 150%/yr edge), but on this test period it did not pay: tilting a
minimum-variance core towards weak signals added turnover and 2020 losses. That is a finding about the
signals, not a reason to switch back to the uncalibrated rule after seeing the test period.

### Alpha-scaling sensitivity (same v2 signals)

| alpha_ic   | strategy                  |   CAGR |   Sharpe |   Avg Turnover |   Names Held |   Interior Weights |   MinVar Overlap |
|:-----------|:--------------------------|-------:|---------:|---------------:|-------------:|-------------------:|-----------------:|
| 0.02       | ML ensemble (baseline)    | 0.0336 |   0.1999 |         0.227  |      54.972  |             0.0966 |           0.8408 |
| 0.02       | MLP, 3-seed               | 0.0412 |   0.2305 |         0.2051 |      54.4206 |             0.0883 |           0.8342 |
| 0.02       | GRU 12w, 3-seed (primary) | 0.0475 |   0.2558 |         0.1311 |      54.028  |             0.0801 |           0.8257 |
| 0.05       | ML ensemble (baseline)    | 0.0139 |   0.1306 |         0.3041 |      53.5234 |             0.0638 |           0.7407 |
| 0.05       | MLP, 3-seed               | 0.0266 |   0.1757 |         0.2848 |      53.3084 |             0.0636 |           0.7333 |
| 0.05       | GRU 12w, 3-seed (primary) | 0.0346 |   0.205  |         0.1566 |      52.9346 |             0.0563 |           0.7285 |
| 0.1        | ML ensemble (baseline)    | 0.0169 |   0.1474 |         0.3611 |      52.3271 |             0.0434 |           0.6707 |
| 0.1        | MLP, 3-seed               | 0.0251 |   0.1729 |         0.3228 |      52.2991 |             0.0462 |           0.6608 |
| 0.1        | GRU 12w, 3-seed (primary) | 0.0405 |   0.2298 |         0.1818 |      52.0467 |             0.0408 |           0.6582 |
| none (v1)  | ML ensemble (baseline)    | 0.0791 |   0.3579 |         0.3986 |      50.8411 |             0.0166 |           0.5355 |
| none (v1)  | MLP, 3-seed               | 0.082  |   0.3689 |         0.3483 |      50.8131 |             0.0164 |           0.5357 |
| none (v1)  | GRU 12w, 3-seed (primary) | 0.0817 |   0.3703 |         0.2007 |      50.8879 |             0.0173 |           0.5472 |

![Alpha scaling](alpha_scaling.png)

A long-only optimizer with a 2% cap lands on "corner" solutions at every scaling (about 50 names at
the cap, few weights in between), so the number of names barely moves. What changes is *who decides
which names*: with v1's uncalibrated scaling the score ranking alone picks them and the covariance
matrix is ignored (low overlap with the minimum-variance holdings); as the IC prior shrinks, the risk
model takes over and holdings converge towards minimum variance. The IC prior of 0.05 was fixed before the v2 run; the other values are a
sensitivity check, not a menu to choose from after the fact.

## Statistical comparison

Paired circular block bootstrap (2000 replicates, 8-week
blocks) on weekly net returns. Holm adjustment within each pre-specified family: **A** compares the MLP, the
primary GRU and the blend against the ML baseline; **B** asks whether each signal beats its own zero-alpha
(minimum-variance) portfolio. Sharpe intervals are descriptive.

| family                            | strategy                  | baseline                |   annual_mean_difference |   mean_ci_low |   mean_ci_high |   sharpe_difference |   sharpe_ci_low |   sharpe_ci_high |   tracking_error |   mean_p_value |   holm_p_value |
|:----------------------------------|:--------------------------|:------------------------|-------------------------:|--------------:|---------------:|--------------------:|----------------:|-----------------:|-----------------:|---------------:|---------------:|
| A: model vs ML baseline           | MLP, 3-seed               | ML ensemble (baseline)  |                   0.0103 |       -0.0379 |         0.0616 |              0.045  |         -0.1792 |           0.2032 |           0.0297 |         0.6857 |         1      |
| A: model vs ML baseline           | GRU 12w, 3-seed (primary) | ML ensemble (baseline)  |                   0.0166 |       -0.0306 |         0.0714 |              0.0744 |         -0.1278 |           0.1935 |           0.0343 |         0.5312 |         1      |
| A: model vs ML baseline           | GRU + ML blend            | ML ensemble (baseline)  |                  -0.0022 |       -0.0284 |         0.0276 |             -0.0045 |         -0.1327 |           0.0688 |           0.023  |         0.8771 |         1      |
| B: signal vs zero-alpha portfolio | ML ensemble (baseline)    | Min variance (no alpha) |                  -0.0465 |       -0.1549 |         0.0352 |             -0.2239 |         -0.4354 |           0.0829 |           0.055  |         0.3548 |         0.9115 |
| B: signal vs zero-alpha portfolio | MLP, 3-seed               | Min variance (no alpha) |                  -0.0362 |       -0.1091 |         0.0248 |             -0.1789 |         -0.3711 |           0.0515 |           0.045  |         0.3038 |         0.9115 |
| B: signal vs zero-alpha portfolio | GRU 12w, 3-seed (primary) | Min variance (no alpha) |                  -0.0299 |       -0.0917 |         0.0259 |             -0.1495 |         -0.3418 |           0.0612 |           0.041  |         0.3253 |         0.9115 |

Tracking error between strategies sharing one optimizer and universe is small, so with 107 weeks even
economically meaningful differences (1–3% a year) cannot be distinguished from noise.

## Costs and subperiods

| strategy                  |   cost_bps |    CAGR |   Sharpe |
|:--------------------------|-----------:|--------:|---------:|
| ML ensemble (baseline)    |          0 |  0.031  |   0.1947 |
| ML ensemble (baseline)    |         10 |  0.0139 |   0.1306 |
| ML ensemble (baseline)    |         25 | -0.0111 |   0.0347 |
| ML ensemble (baseline)    |         50 | -0.0514 |  -0.1251 |
| MLP, 3-seed               |          0 |  0.0428 |   0.2378 |
| MLP, 3-seed               |         10 |  0.0266 |   0.1757 |
| MLP, 3-seed               |         25 |  0.0028 |   0.0824 |
| MLP, 3-seed               |         50 | -0.0357 |  -0.0732 |
| GRU 12w, 3-seed (primary) |          0 |  0.044  |   0.2417 |
| GRU 12w, 3-seed (primary) |         10 |  0.0346 |   0.205  |
| GRU 12w, 3-seed (primary) |         25 |  0.0206 |   0.15   |
| GRU 12w, 3-seed (primary) |         50 | -0.0022 |   0.0582 |
| GRU + ML blend            |          0 |  0.0272 |   0.1782 |
| GRU + ML blend            |         10 |  0.0139 |   0.1262 |
| GRU + ML blend            |         25 | -0.0058 |   0.0482 |
| GRU + ML blend            |         50 | -0.0379 |  -0.0817 |
| Equal weight (1/N)        |          0 |  0.1019 |   0.43   |
| Equal weight (1/N)        |         10 |  0.0993 |   0.4217 |
| Equal weight (1/N)        |         25 |  0.0953 |   0.4093 |
| Equal weight (1/N)        |         50 |  0.0888 |   0.3886 |
| Min variance (no alpha)   |          0 |  0.0766 |   0.3771 |
| Min variance (no alpha)   |         10 |  0.0711 |   0.3545 |
| Min variance (no alpha)   |         25 |  0.0629 |   0.3206 |
| Min variance (no alpha)   |         50 |  0.0494 |   0.2641 |

| strategy                  | period   |    CAGR |   Sharpe |   Max Drawdown |
|:--------------------------|:---------|--------:|---------:|---------------:|
| ML ensemble (baseline)    | pre_2020 |  0.1239 |   0.6646 |        -0.149  |
| ML ensemble (baseline)    | 2020     | -0.1154 |  -0.187  |        -0.4015 |
| MLP, 3-seed               | pre_2020 |  0.0992 |   0.5378 |        -0.1498 |
| MLP, 3-seed               | 2020     | -0.0623 |  -0.0331 |        -0.376  |
| GRU 12w, 3-seed (primary) | pre_2020 |  0.121  |   0.6522 |        -0.146  |
| GRU 12w, 3-seed (primary) | 2020     | -0.0698 |  -0.07   |        -0.3584 |
| GRU + ML blend            | pre_2020 |  0.1159 |   0.6265 |        -0.1458 |
| GRU + ML blend            | 2020     | -0.1071 |  -0.1801 |        -0.3789 |
| Equal weight (1/N)        | pre_2020 |  0.1302 |   0.6481 |        -0.1622 |
| Equal weight (1/N)        | 2020     |  0.0596 |   0.329  |        -0.3918 |
| Min variance (no alpha)   | pre_2020 |  0.1226 |   0.7284 |        -0.1399 |
| Min variance (no alpha)   | 2020     |  0.0065 |   0.1581 |        -0.321  |
| Market (FF)               | pre_2020 |  0.166  |   0.8527 |        -0.1611 |
| Market (FF)               | 2020     |  0.1859 |   0.6589 |        -0.3386 |

## Robustness: dollar-volume universe

The primary universe ranks 2013 **share** volume, which favours low-priced, high-share-count names
(BAC, F, GE, PFE, C, T). This run re-ranks by 2013 average **dollar** volume (split-adjusted price ×
split-adjusted volume), closer to "largest companies", and repeats the entire pipeline unchanged. In that universe the primary GRU's mean-return difference versus the ML baseline is -1.28% (Holm p = 1.000).

|                           | CAGR   |   Sharpe |   Sortino | Max Drawdown   |   Calmar | Win Rate   | Avg Turnover   | Names Held   | MinVar Overlap   |
|:--------------------------|:-------|---------:|----------:|:---------------|---------:|:-----------|:---------------|:-------------|:-----------------|
| ML ensemble (baseline)    | 3.20%  |    0.194 |     0.26  | -35.48%        |    0.09  | 59.81%     | 24.00%         | 52.9         | 76%              |
| MLP, 3-seed               | 3.65%  |    0.21  |     0.29  | -33.99%        |    0.107 | 58.88%     | 23.22%         | 53.0         | 77%              |
| GRU 12w, 3-seed (primary) | 2.00%  |    0.144 |     0.196 | -34.64%        |    0.058 | 59.81%     | 15.12%         | 52.8         | 76%              |
| GRU + ML blend            | 2.82%  |    0.178 |     0.238 | -34.57%        |    0.082 | 59.81%     | 20.05%         | 52.9         | 76%              |
| Equal weight (1/N)        | 5.92%  |    0.295 |     0.418 | -40.34%        |    0.147 | 59.81%     | 2.79%          | 100.0        | 53%              |
| Min variance (no alpha)   | 6.99%  |    0.349 |     0.484 | -32.19%        |    0.217 | 61.68%     | 8.59%          | 56.8         | 100%             |
| Market (FF)               | 17.45% |    0.703 |     1.001 | -33.86%        |    0.515 | 63.55%     | 0.00%          |              |                  |

## v1 reference run (original specification, same machine)

Re-running the unchanged v1 code reproduced the committed v1 numbers (neural models exactly; the ML
baseline within 0.002 Sharpe). Turnover here is v1's definition, including the initial build and
final liquidation.

| strategy         | CAGR   |   Sharpe | Max Drawdown   | Avg Turnover   | mean rank IC   |
|:-----------------|:-------|---------:|:---------------|:---------------|:---------------|
| ml_ensemble      | 4.95%  |    0.264 | -42.44%        | 40.92%         | 0.0215         |
| mlp              | 11.38% |    0.477 | -40.11%        | 47.47%         | 0.0253         |
| gru_12w_seed42   | 7.42%  |    0.342 | -41.67%        | 32.59%         | 0.0298         |
| gru_ml_blend     | 5.08%  |    0.27  | -43.16%        | 35.58%         | 0.0282         |
| market_benchmark | 17.45% |    0.703 | -33.86%        | 0.00%          |                |

## Interpretation and limitations

- **The universe dominates.** Holding a constrained, diversified slice of a 2013 share-volume universe trailed
  the cap-weighted market over 2018–2020 regardless of the signal. Compare models with the equal-weight and
  minimum-variance portfolios, not with the market.
- **Signals are weak.** Mean rank ICs of a few hundredths are typical for weekly residual returns from price
  features; nothing here survives a multiple-testing adjustment at conventional levels unless stated above.
- **Recurrence is not shown to matter.** Compare the 3-seed GRU against the 3-seed MLP (same loss, data and
  ensembling) and the 4/12/26-week windows; similar results mean the hand-built features already summarize
  most of the history the GRU sees.
- **Remaining limitations:** survivorship bias in the supplied constituent list, static sectors, a single short
  evaluation era containing the 2020 shock, and no market-impact model.

## Reproducibility and provenance

`python scripts/fetch_data.py`, `python -m pytest -q`, `python scripts/run_experiment.py`, then
`python scripts/run_experiment.py --universe dollar_volume --output results/robustness_dollar_volume` and
`python scripts/render_report.py`. The v1 reference scores live in `results/v1_original_spec`. Configuration is
in `config.json`, refit boundaries in `timing_audit.csv`, package versions in `environment.txt`. Seeds are fixed;
BLAS/hardware differences can still move results slightly.

Course assignment and original notebook: Oualid Missaoui, *Deep Learning in Finance, Baruch MFE*, repository
`omroot/DLinFinance-BaruchMFE2026`, snapshot `5e769a452bd9e9b09a8d38986d250093e8643e81`. v1 and v2 were
prepared with AI assistance; disclose assistance according to course rules.
