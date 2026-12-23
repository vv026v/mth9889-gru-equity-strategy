# Rose extension: GRU ablations and a conditional-autoencoder risk model

Branch `Rose`, built on v2 (`lding`). Two additions that the assignment asks for and v2 lacked:

1. **Ablation studies of the 12-week GRU alpha model** — which components matter, with a
   permuted-label control and a random-score null (`results_ablation_risk/ablation/`).
2. **A deep-learning covariance estimate** — a conditional autoencoder factor model from the
   Deep Factor Models lecture, compared with sample, Ledoit-Wolf and PCA risk models inside the
   same optimizer (`results_ablation_risk/covariance/`).

Everything uses the v2 data, universe, features, labels, execution timing, caps (2% stock,
25% sector), 10 bps costs and 107 test weeks (execution 2018-11-05 to liquidation 2020-11-23).

## Headline

- **No ablation separates from the full GRU, and the full GRU cannot be separated from a model
  trained on shuffled labels.** Full GRU rank IC 0.0196 (t = 1.04); permuted-label control 0.0146
  (t = 0.90); paired difference t = −0.27.
- **Portfolio Sharpe ratios of every GRU variant (0.07–0.25) lie inside the range produced by
  random scores (0.03–0.28; mean 0.13, sd 0.07).** 45% of 20 random-score portfolios beat the full
  GRU's Sharpe of 0.12. A Sharpe difference of 0.1 is within stock-picking luck at this sample size.
- **The conditional-autoencoder covariance predicts next-week returns better than Ledoit-Wolf**
  (mean Gaussian log-likelihood per name +0.12 to +0.15, paired t = 4.7 to 6.5), and its volatility
  forecasts are slightly better calibrated. It does **not** give lower realized risk or a better
  Sharpe in the optimizer, and it roughly triples minimum-variance turnover.
- Both results are consistent with v2's conclusion: on 107 weeks, no deep component demonstrably
  adds portfolio value, and the optimizer is dominated by the position and sector caps.

## 1. Ablations of the 12-week GRU

Setup: 5 seeds per variant (42, 7, 2026, 11, 99), averaged as standardized scores (v2's
ensembling). Every variant uses the same eligible rows, refit schedule (every 13 weeks), purge gap,
validation block, alpha scaling and optimizer. Each changes one thing:

| Variant | Change |
|---|---|
| `full` | none (21 features, IC loss, refit on validation, true labels) |
| `drop_momentum` / `drop_reversal` / `drop_volatility` / `drop_technical` / `drop_factor_betas` | remove one feature group (4 / 2 / 4 / 6 / 5 features) |
| `mse_loss` | pooled MSE objective and MSE early stopping (the v1 objective) instead of the IC loss |
| `no_refit` | keep the validation-selected model; do not refit on all matured labels |
| `permuted_labels` | shuffle labels across stocks within each date, in training and validation: a null control that must have no skill |
| `random_00 … random_19` | independent N(0,1) scores on the eligible names, same optimizer: the zero-skill portfolio distribution |

### Signal quality (rank IC against the realized residual label)

| Variant | Seed-mean IC | Seed sd | Ensemble IC | t-stat | Δ IC vs full | Δ t |
|---|---:|---:|---:|---:|---:|---:|
| full | 0.0195 | 0.0035 | 0.0196 | 1.04 | – | – |
| drop_momentum | 0.0254 | 0.0208 | 0.0330 | 1.84 | +0.013 | 0.66 |
| drop_reversal | 0.0257 | 0.0111 | 0.0276 | 1.46 | +0.008 | 0.85 |
| drop_volatility | 0.0199 | 0.0166 | 0.0230 | 1.27 | +0.003 | 0.25 |
| drop_technical | 0.0247 | 0.0183 | 0.0300 | 1.57 | +0.010 | 1.04 |
| drop_factor_betas | 0.0059 | 0.0070 | 0.0071 | 0.47 | −0.013 | −0.62 |
| mse_loss | 0.0287 | 0.0047 | 0.0329 | 1.80 | +0.013 | 1.45 |
| no_refit | 0.0104 | 0.0055 | 0.0073 | 0.39 | −0.012 | −2.13 |
| **permuted_labels (null)** | 0.0066 | 0.0114 | 0.0146 | 0.90 | −0.005 | −0.27 |

Δ t is the paired t-statistic of the weekly IC difference against `full`. With eight comparisons,
a |t| near 2 is not significant after correction.

### Portfolio evidence (net of 10 bps, same optimizer)

| Strategy | CAGR | Sharpe | Max drawdown | Turnover | Mean-return gain vs full (95% CI) | Holm p |
|---|---:|---:|---:|---:|---|---:|
| full | 1.3% | 0.122 | −36.9% | 0.17 | – | – |
| drop_momentum | 3.9% | 0.223 | −37.8% | 0.17 | +2.7% (−1.8, +8.3) | 1.00 |
| drop_reversal | 1.3% | 0.126 | −37.5% | 0.18 | +0.2% (−2.2, +2.5) | 1.00 |
| drop_volatility | 2.1% | 0.153 | −36.9% | 0.18 | +0.8% (−1.6, +3.1) | 1.00 |
| drop_technical | 4.5% | 0.245 | −36.1% | 0.17 | +2.9% (+0.8, +5.2) | 0.07 |
| drop_factor_betas | −0.7% | 0.065 | −42.7% | 0.22 | −1.2% (−9.1, +4.9) | 1.00 |
| mse_loss | 2.2% | 0.157 | −37.7% | 0.23 | +1.0% (−1.4, +3.4) | 1.00 |
| no_refit | 2.1% | 0.151 | −36.3% | 0.16 | +0.7% (−0.8, +2.1) | 1.00 |
| permuted_labels | 4.5% | 0.245 | −35.0% | 0.20 | +2.8% (−2.6, +9.5) | 1.00 |

**Random-score null (20 draws):** Sharpe mean 0.131, sd 0.074, range 0.025 to 0.276; CAGR mean
1.5%, sd 1.9%. The full GRU's Sharpe (0.122) is above 55% of the random portfolios and below 45% of them.

### What the ablations say

- **Temporal signal is not distinguishable from noise.** The full model's IC t-stat (1.04) matches
  the shuffled-label control (0.90). This is the cleanest evidence in the project that a 107-week
  test cannot confirm any GRU signal, and it is the same conclusion as v2's seed analysis.
- **Factor betas are the only feature group whose removal consistently lowers IC** (0.0195 to 0.0059,
  with seed sd 0.007 so the drop is larger than seed noise). This is the one result in line with the
  lecture's view that exposures matter, but the paired test is not significant (t = −0.62).
- **Removing momentum, reversal or technical features raises the point estimate of IC**
  (0.028–0.033), none significantly. The hand-built technical block may add noise more than signal.
- **The IC loss is not shown to help.** MSE training reaches a higher IC (0.0329 vs 0.0196, t = 1.45,
  not significant). v2's motivation (pooled MSE sits at the all-zero error) did not turn into a
  measurable IC deficit.
- **Refit on validation is the one near-significant signal effect**: without it IC falls
  (t = −2.13, uncorrected p ≈ 0.04; not significant after correction for eight comparisons),
  yet Sharpe is slightly higher. Signal and portfolio results disagree in sign, which is
  what noise looks like.
- **`drop_technical` has a raw p of 0.009 for mean return (Holm 0.07)** but no IC difference
  (t = 1.04); its portfolio effect is not backed by a signal effect and is not corrected-significant.
- **Seed noise is as large as the effects.** Seed-level IC standard deviations reach 0.021 for single
  variants. The v2 three-seed GRU had Sharpe 0.205; the same model with five seeds has 0.122.
  Changing the ensemble composition moves Sharpe by 0.08, about the size of every gap discussed above.

## 2. Conditional-autoencoder risk model

### Method (Deep Factor Models lecture, Gu-Kelly-Xiu 2021)

- **Beta network** `β(z)`: maps a stock's 21 standardized characteristics plus a constant to K
  exposures; one set of weights shared by all stocks. `ca_deep_*` has one ReLU hidden layer of 16 units;
  `ca_linear_k3` and `ca_linear_k5` have no hidden layer (the instrumented-PCA cousin).
- **Factor layer**: one linear map from P = 22 managed portfolios `x_s = (Z'Z + ridge)^-1 Z'r_{s+1}`
  to K factors. There is no intercept, so predictability can only flow through exposures.
- **Training**: next-week return `r_{s+1} ≈ β(z_s)·f_{s+1}`, squared error, on the latest 156 weeks
  of known returns, refit every 13 weeks, the last 26 weeks used for early stopping, three seeds
  whose covariances are averaged.
- **Covariance at signal date t**: `Σ_t = B_t Σ_f B_t' + D`, with `B_t = β(z_t)`, `Σ_f` the factor
  covariance and `D` the diagonal residual variance over the trailing 52 weeks, annualized by 52.
- **Controls**: sample (52 weeks), Ledoit-Wolf (the v2 baseline), and static PCA factor models with
  K = 3 and 5 estimated on the same 156-week window and updated with the same weekly information.
- **Look-ahead**: a test confirms the estimate at `t` is unchanged when returns after `t` are
  altered, and a mutation check confirms the test fails when earlier data is altered.

A bug caught on the way: the first version had no constant characteristic. Standardized
characteristics cannot represent the common market move, so market risk was booked as diversifiable
residual risk and the minimum-variance portfolio's predicted volatility was 4% against 17% realized.
Adding the constant (the lecture's "94 characteristics + constant") fixed it.

### Risk-model quality (before any alpha)

| Risk model | Log-lik/name | Δ vs Ledoit-Wolf (t) | Min-var realized vol | Predicted vol | Realized / predicted | Condition number | Min-var turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| sample | −1.2e6 (singular) | – | **22.6%** | 16.4% | 1.38 | 4e8 | 0.08 |
| **ledoit_wolf** | 1.716 | – | 22.7% | 15.0% | 1.51 | 276 | 0.08 |
| pca_k3 | 1.797 | +0.081 (1.66) | 25.1% | 16.2% | 1.55 | 464 | 0.05 |
| pca_k5 | 1.786 | +0.070 (1.33) | 25.4% | 16.4% | 1.55 | 472 | 0.05 |
| ca_linear_k3 | 1.853 | +0.137 (5.71) | 23.0% | 17.3% | 1.33 | 347 | 0.22 |
| ca_linear_k5 | **1.869** | **+0.153 (6.52)** | 23.4% | 18.1% | **1.30** | 354 | 0.24 |
| ca_deep_k3 | 1.836 | +0.120 (4.71) | 23.9% | 17.6% | 1.36 | 321 | 0.23 |
| ca_deep_k5 | 1.851 | +0.135 (5.42) | 24.1% | 18.4% | 1.31 | 360 | 0.25 |

Log-likelihood is the mean-zero Gaussian log-likelihood of the next holding period's realized returns
under the model's weekly covariance, averaged per name and over 107 weeks. Paired differences use
the same weeks; t-stats treat weeks as independent, which flatters them somewhat.
CA vs PCA: +0.055 (t = 1.54) for linear K = 3, +0.039 (t = 1.14) for deep K = 3 and +0.065 (t = 1.67) for deep K = 5,
not significant, and +0.084 (t = 2.00) for linear K = 5, borderline before any multiple-comparison correction;
the one-hidden-layer network is worse than the linear one at K = 3 (−0.017, t = −3.5) and K = 5 (−0.019, t = −3.8).

### Alpha × risk-model grid (net Sharpe)

| Risk model | Min-variance | ML ensemble | MLP, 3 seeds | GRU 12w, 3 seeds |
|---|---:|---:|---:|---:|
| sample | 0.356 | 0.151 | 0.190 | 0.208 |
| ledoit_wolf | 0.355 | 0.131 | 0.176 | 0.205 |
| pca_k3 | 0.363 | 0.188 | 0.217 | 0.232 |
| pca_k5 | 0.350 | 0.204 | 0.236 | 0.271 |
| ca_linear_k3 | 0.382 | 0.195 | 0.236 | 0.225 |
| ca_linear_k5 | 0.373 | 0.196 | 0.271 | 0.234 |
| ca_deep_k3 | 0.322 | 0.187 | 0.249 | 0.222 |
| ca_deep_k5 | 0.245 | 0.141 | 0.210 | 0.223 |

Equal weight (no risk model) is 0.422 in every row. No risk model differs from Ledoit-Wolf
significantly in any column (smallest Holm-adjusted p within a portfolio is 0.55).

### What the risk-model results say

- **Better likelihood, same portfolios.** The autoencoder factor model predicts out-of-sample returns
  better than Ledoit-Wolf and understates risk less (realized/predicted 1.3 vs 1.5). It does not
  deliver lower realized volatility: the sample and Ledoit-Wolf minimum-variance portfolios had the
  lowest realized volatility (22.6% and 22.7%), the autoencoder models 23-24%, and PCA the highest
  (25%), although PCA and the autoencoders all beat Ledoit-Wolf on likelihood.
- **Why the portfolio barely moves.** With a 2% stock cap, a 25% sector cap and an L2 penalty, the
  optimizer holds about 50 names whatever the covariance. A singular sample covariance performs
  like Ledoit-Wolf (0.356 vs 0.355), the clearest sign the risk model is not the binding input.
- **The CA covariance changes every week**, because `B_t` follows the features. Minimum-variance
  turnover is 0.22 to 0.25 vs 0.08 for Ledoit-Wolf, a cost drag at 10 bps.
- **A deeper network did not help**: the linear beta map had a better likelihood than the ReLU
  network at K = 3, in line with the lecture's warning that flexibility fits noise in returns.
- All ordering of risk models by Sharpe is within noise; in particular the best Sharpe cells
  (`pca_k5` for the GRU, `ca_linear_k5` for the MLP, `ca_linear_k3` for minimum variance) should not be read as winners.

### Sensitivity to the position cap (4% and 5%)

The 2% stock cap comes from the course baseline (`max_weight = 0.02`). On 100 stocks it forces about 50 holdings, so
`python scripts/run_covariance.py --max-weight 0.04` and `--max-weight 0.05` reran the whole alpha x risk-model grid with
the same saved alpha scores (outputs in `results_ablation_risk/covariance_cap4/` and `covariance_cap5/`). Cap is a sensitivity,
not a selection: the main results stay at 2%.

| Cap | Names held (GRU) | GRU Sharpe | MLP | ML ensemble | Min variance | Equal weight |
|---|---:|---:|---:|---:|---:|---:|
| 2% | 53 | 0.205 | 0.176 | 0.131 | 0.355 | 0.422 |
| 4% | 30 | 0.279 | 0.134 | 0.165 | 0.358 | 0.422 |
| 5% | 26 | 0.390 | 0.132 | 0.245 | 0.371 | 0.422 |

(Ledoit-Wolf risk model.) Findings:

- **Signals:** the GRU's mean-return edge over the ML ensemble is +1.7%, +2.7% and +3.5% a year at 2%, 4% and 5%, with 95%
  intervals that all include zero (5%: [-2.8%, +10.0%]); versus equal weight it stays negative (-7.2%, -5.8%, -3.3%, none significant
  after Holm). A concentrated 26-name book amplifies luck as well as skill, so the GRU's 0.390 should not be read as a discovery.
- **Risk models matter more with room to act:** the Sharpe range across the eight risk models for the GRU grows from 0.07 (2%) to
  0.13 (4%) and 0.23 (5%), and minimum-variance realized volatility under Ledoit-Wolf falls from 22.7% to 19.5% and 19.0%.
- **But better likelihood still does not mean less realized risk:** at 5% the sample and Ledoit-Wolf minimum-variance books have the
  lowest realized volatility (18.7% and 19.0%), the autoencoders 20.4-21.9%, PCA the highest (23.2-24.0%).
- The closest thing to a risk-model effect is PCA hurting the GRU at 5% (-3.5% a year for K = 3, raw p = 0.013; -4.7% for K = 5,
  raw p = 0.009), which does not survive the Holm adjustment (0.08 and 0.07).
- Turnover rises with the cap (GRU 0.16 -> 0.27, MLP 0.29 -> 0.52), a cost drag at 10 bps.

### Sensitivity to the number of factors (K = 7)

A check at K = 7 (`python scripts/run_covariance.py --k-check 7`, outputs in `results_ablation_risk/covariance_k7/`) shows no benefit
from more factors:

| K | PCA log-lik | AE linear log-lik | AE deep log-lik |
|---|---:|---:|---:|
| 3 | 1.797 | 1.853 | 1.836 |
| 5 | 1.786 | 1.869 | 1.851 |
| 7 | 1.784 | 1.873 | 1.856 |

- PCA's likelihood is flat to slightly worse as K grows (the first 3, 5 and 7 components explain 48%, 55% and 60% of variance).
  The autoencoders gain only about 0.004 to 0.005 from K = 5 to K = 7, far inside the noise.
- At K = 7 the autoencoders still beat Ledoit-Wolf (linear +0.157, t = 6.7; deep +0.140, t = 5.6) while PCA does not
  (+0.068, t = 1.3); linear AE vs PCA is +0.088 (t = 2.1).
- Portfolio Sharpe is again unchanged within noise (GRU: PCA 0.236, AE linear 0.214, AE deep 0.214
  vs Ledoit-Wolf 0.205); the smallest Holm-adjusted p-value is 0.91.
- K was fixed at 3 and 5 in advance and not chosen on the test period; K = 7 is reported as a sensitivity, not a selection.

## Limitations

- 107 test weeks, one regime shock (2020), one universe with survivorship bias. These tests can
  rule out large effects, not confirm small ones.
- The alpha signals in the grid are the saved v2 scores, not retrained for each risk model.
- Factor covariance uses residuals partly in-sample, because the autoencoder is fit on weeks that
  overlap the trailing 52-week window used for `D`; PCA has the same property.
- The random-score null has no week-to-week persistence, so its turnover is higher than a real
  signal's; the comparison favors real signals slightly.
- Hyperparameters of the autoencoder (K, hidden sizes, ridge) were fixed in advance from the
  lecture and tried at K = 3 and 5 only; the test period was seen when diagnosing the missing
  constant, as the reported bug fix describes.
- v2 itself was designed after seeing v1's test results, so its p-values are somewhat optimistic.

## Reproduce

```bash
python -m pytest -q                                   # 33 tests
python scripts/run_ablations.py --seeds 5             # about 19 minutes
python scripts/run_covariance.py                      # about 2 minutes
```

Outputs: `results_ablation_risk/ablation/{signal_ablation,performance,significance_vs_full,random_null_summary,weekly_ic,training_log}.csv`
and `results_ablation_risk/covariance/{risk_quality,performance,loglik_paired,significance_vs_ledoit_wolf,loglik_by_week,fit_info}.csv`.
Code: `src/equity/ablation.py`, `src/equity/risk.py`, `tests/test_rose.py`, and small backward-compatible
hooks in `config.py`, `models.py` and `experiment.py` (loss option, risk-model hook, predicted-volatility column).
