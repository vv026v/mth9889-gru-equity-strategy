# Why neither memory nor nonlinearity helped

The GRU (history + nonlinearity), the MLP (nonlinearity only) and the tree ensemble all land within noise of
each other, and none beats equal weight. This note measures why, from the data and the saved results
(`python scripts/diagnose_signal.py`; nothing is retrained). There are four reasons, and they compound.

Throughout, IC is the within-date Spearman correlation between a feature (or model score) and the next
week's FF5-residual label, averaged over weeks; t is its mean divided by its standard error across weeks.
"Pre-test" runs from 2000-01-07 to 2018-10-26 (930 weeks with
features and a label); the "3 years before the test" is the 156 weeks a first
refit would see.

## 1. The signal is real but tiny, and the target is almost pure noise

- The average feature has |IC| = **0.009**. Over the pre-test weeks only
  **8 of 21** features reach |t| > 2, and in the 3 years a
  refit actually trains on, only **1** (see section 3).
- The best model IC in the test is 0.034, so the models explain roughly IC² ≈ **0.11%** of the
  variance of next week's residual return. The label has no persistence (lag-1 rank autocorrelation
  -0.010).
- One week's IC has a standard deviation of 0.19 for the GRU, against
  0.10 if the 100 stocks were independent: common sector and style shocks make
  each week a smaller sample than it looks.
- Capacity is large relative to the information: the GRU has 1,889 parameters (MLP
  369), and each refit sees 156 weekly cross-sections of 100 stocks.
- The evidence of noise-fitting: the linear ElasticNet has the best IC of the three classical members
  (0.036 vs random forest 0.028, XGBoost
  0.024); the MLP's seeds span 0.013–0.040, wider than the
  gap between model families; and the GRU (IC 0.0196) cannot be told
  apart from the same GRU trained on shuffled labels (0.0146;
  `results_ablation_risk/REPORT.md`).

## 2. The history was already in the features

The 21 inputs are themselves summaries of the past (momentum over 4–52 weeks, volatility over 4–26 weeks,
52-week betas, moving-average distances). The median feature has a week-to-week rank correlation of
**0.95**, and still 0.34 after 11 weeks, so a
12-week sequence mostly repeats the same numbers. The slowest (`vol_26w`, `beta_HML`, `beta_Mkt-RF`, `beta_RMW`, `beta_CMA`) barely move at all.

The part that does change is the short-horizon block, and its history has a known shape: recent weeks
reverse, older weeks continue. For `mom_4w`, `rev_1w`, `rev_2w`, `bb_position_20w`, `dist_ma_10w`, the value from
11 weeks ago predicts with the opposite sign to today's. That term structure is a linear combination of the
multi-horizon momentum features every model already sees (12-week minus 4-week momentum is roughly weeks
5–12), so the GRU's memory had little new to read. Consistent with this, 4-, 12- and 26-week windows
perform alike (IC 0.020, 0.021,
0.019 for seed 42).

| Feature | Group | Lag-1 corr | Lag-11 corr | IC, pre-test | IC t | IC of 11-week-old value |
|---|---|---:|---:|---:|---:|---:|
| `vol_26w` | volatility | 0.99 | 0.88 | +0.012 | +2.1 | +0.013 |
| `beta_HML` | factor_betas | 0.98 | 0.84 | -0.003 | -0.5 | -0.001 |
| `beta_Mkt-RF` | factor_betas | 0.98 | 0.81 | -0.026 | -4.0 | -0.016 |
| `beta_RMW` | factor_betas | 0.98 | 0.78 | -0.018 | -2.8 | -0.011 |
| `beta_CMA` | factor_betas | 0.97 | 0.78 | -0.000 | -0.0 | +0.001 |
| `beta_SMB` | factor_betas | 0.97 | 0.76 | +0.002 | +0.4 | +0.003 |
| `mom_52w` | momentum | 0.97 | 0.77 | +0.007 | +1.2 | +0.013 |
| `dist_ma_50w` | technical | 0.96 | 0.66 | +0.000 | +0.0 | +0.013 |
| `vol_12w` | volatility | 0.96 | 0.65 | +0.009 | +1.7 | +0.015 |
| `macd_signal_w` | technical | 0.95 | 0.04 | -0.009 | -1.7 | +0.001 |
| `mom_26w` | momentum | 0.95 | 0.55 | +0.001 | +0.2 | +0.010 |
| `rsi_14w` | technical | 0.91 | 0.20 | -0.005 | -0.9 | +0.009 |
| `mom_12w` | momentum | 0.89 | 0.09 | -0.006 | -1.1 | +0.005 |
| `bb_position_20w` | technical | 0.86 | 0.16 | -0.011 | -2.2 | +0.009 |
| `return_autocorr_12w` | technical | 0.85 | 0.06 | +0.004 | +0.9 | +0.007 |
| `dist_ma_10w` | technical | 0.81 | 0.01 | -0.015 | -2.9 | +0.014 |
| `vol_4w` | volatility | 0.77 | 0.34 | +0.006 | +1.3 | +0.010 |
| `mom_4w` | momentum | 0.70 | 0.01 | -0.014 | -2.8 | +0.014 |
| `vol_change` | volatility | 0.62 | -0.04 | -0.002 | -0.4 | -0.002 |
| `rev_2w` | reversal | 0.44 | 0.00 | +0.024 | +4.7 | -0.019 |
| `rev_1w` | reversal | -0.03 | 0.00 | +0.022 | +4.4 | -0.016 |

## 3. The relationships changed in the test period

The six strongest pre-test features, IC (t) by period:

| Feature | 2000–2018 | 3 years before test | Nov 2018–2019 | 2020 |
|---|---:|---:|---:|---:|
| `rev_2w` | +0.024 (+4.7) | +0.007 (+0.6) | -0.007 (-0.3) | -0.047 (-1.9) |
| `rev_1w` | +0.022 (+4.4) | +0.015 (+1.3) | +0.013 (+0.7) | -0.025 (-1.2) |
| `beta_Mkt-RF` | -0.026 (-4.0) | -0.032 (-2.1) | -0.028 (-1.3) | +0.017 (+0.5) |
| `dist_ma_10w` | -0.015 (-2.9) | -0.006 (-0.5) | -0.011 (-0.5) | +0.028 (+1.1) |
| `mom_4w` | -0.014 (-2.8) | -0.001 (-0.0) | +0.017 (+0.8) | +0.053 (+2.0) |
| `beta_RMW` | -0.018 (-2.8) | -0.019 (-1.3) | +0.010 (+0.5) | -0.022 (-0.7) |

Two things stand out. First, even before the test the 3-year training window shows little: only
`beta_Mkt-RF` clears |t| > 2 there. Second, 5 of these 6 changed sign in 2020: short-term
reversal stopped working, recent 4-week winners kept winning, and high-beta stocks did better on a residual
basis. Each test-period IC is noisy on its own (|t| ≤ 2 over 61 and 46 weeks), but the pattern is shared. A model
that learned the earlier relationships was positioned the wrong way, and a more flexible model only fits the
old regime more precisely. The portfolios show the same split (net Sharpe, `sharpe_by_period.csv`):

| Strategy | Names held | Sharpe before 2020 | Sharpe in 2020 |
|---|---:|---:|---:|
| GRU 12w, 3 seeds | 53 | +0.65 | -0.07 |
| MLP, 3 seeds | 53 | +0.54 | -0.03 |
| ML ensemble | 53 | +0.66 | -0.19 |
| GRU + ML blend | 53 | +0.63 | -0.18 |
| Equal weight | 100 | +0.65 | +0.33 |
| Min variance | 56 | +0.73 | +0.16 |
| Market |  | +0.85 | +0.66 |

## 4. The portfolio dilutes what is left, and 107 weeks cannot measure it

| Pair | Holdings overlap | Weekly return correlation | Tracking error |
|---|---:|---:|---:|
| GRU 12w, 3 seeds vs ML ensemble | 78% | 0.992 | 3.4% |
| GRU 12w, 3 seeds vs MLP, 3 seeds | 81% | 0.994 | 2.7% |
| GRU 12w, 3 seeds vs Equal weight | 51% | 0.983 | 6.6% |
| GRU 12w, 3 seeds vs Min variance | 73% | 0.988 | 4.1% |

Long-only with a 2% cap, every learned model holds about 53 names, mostly the same ones, and most of the return is
market and style exposure that the factor-neutral label never saw. The GRU's +1.7% a
year over the ML ensemble, against 3.4% tracking error, is t ≈ **0.7**. Even
if that edge were real, reaching t = 2 would take about **17 years** of weekly
data. Detecting an IC gain of 0.01 between two GRU variants would take 3–34
years (`power.csv`). So "not significant" here means the test cannot see edges this small, not that the
models are identical.

## What would settle it

- A positive control: plant a known temporal, nonlinear signal of realistic size (IC ≈ 0.03) in synthetic
  labels and check whether the GRU recovers it and whether 107 weeks detect it. That separates "nothing to
  find" from "cannot measure it".
- Inputs the features do not already summarize (raw daily return sequences), a longer point-in-time test,
  and a wider universe for more independent bets per week.

Files: `feature_diagnostics.csv`, `feature_ic_by_period.csv`, `sharpe_by_period.csv`,
`portfolio_overlap.csv`, `power.csv`, `diagnostics.json`.
