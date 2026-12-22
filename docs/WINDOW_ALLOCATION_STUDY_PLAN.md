# Exploratory training-history and allocation sensitivity (vv_tmp)

Base: main `057b532dca0d88cbf23c5463dbdc16099ae73a44`. The existing test period
has already been examined. This document fixes the following design before running
these additional experiments; it does **not** make them an untouched-test study.
No existing branch, baseline result directory, notebook, or deck is overwritten.

## A. Training history

- Compare rolling caps of **52, 156, 260 matured signal weeks**, including validation.
- Keep **26 validation weeks** identical at each refit, and the existing label purge.
  The initial fitting sets have 25, 129, and usually 233 weeks. Then select the epoch
  count/ElasticNet penalty and refit on the entire matured history for that variant.
  Thus “one year” is not one year plus a separate half-year validation set.
- Retain the formation-date filter (signals after 2013). The first 260-week run has
  **251** available weeks, with all later refits using 260. Report actual counts.
- Keep the 107 original holding periods, 2013 stock universe, 21 features, 12-week
  primary GRU input, shared 26-week eligibility mask, three seeds (42,7,2026),
  13-week refit cadence, loss, regularization, max epochs, and early stopping.
- Retrain **GRU, MLP, classical ensemble** in one environment. GRU is primary;
  MLP/ML are controls. Auxiliary 4/26-week GRUs are omitted to save computation;
  input eligibility still requires the same 26 valid weeks as the baseline.
- Keep **alpha calibration on the common trailing 156-week historical residual
  scale**, independent of the model's training-history cap. Keep covariance on
  52 weeks. This isolates training history from portfolio risk/scaling changes.
- Original default date guard (80 training weeks) remains unchanged for the main
  experiment. The new runner explicitly allows 20 for short-window experiments;
  original minimum row counts, label maturity, purge and validity checks remain.
- Refit the 156-week control locally; do not compare new windows against a saved
  model trained on a different platform. Report differences from saved main output.
- Primary inference: 52 vs 156 and 260 vs 156 for GRU (Holm family of 2); secondary
  MLP/ML comparisons form a family of 4. Use existing paired 8-week bootstrap,
  2,000 draws, 95% pointwise intervals. Report full period and the existing
  pre-2020 / 2020 split (exploratory), signal IC, seed variation and turnover.

## B. Simple allocation rules

- Use the **saved main three-seed GRU/MLP and ML predictions**; no retraining or
  selection of the best history window from A is used for this primary comparison.
- Compare original mean-variance allocation with:
  1. rank-proportional weights: raw weights are ranks 1 through N (average ties);
  2. shifted-score-proportional: raw weights are clipped cross-sectional z + 3.01.
     The baseline's standardization already clips z to [-3,3]. The fixed positive
     shift avoids an infeasible portfolio with fewer than 50 positive-score names.
- Enforce identical long-only/full-investment/2% stock/25% sector caps with
  proportional water filling; no covariance objective in either simple rule.
  This is a simultaneous change in weighting/risk treatment, not pure attribution
  to one scalar risk-aversion parameter.
- Same eligible stocks, execution dates, drifted turnover, 10 bps charges,
  initial/final costs, equal-weight and zero-alpha minimum-variance controls.
- Primary inference: 2 simple GRU rules vs original GRU allocation (Holm family 2).
  Secondary MLP/ML rule comparisons form a family of 4. Baseline contrasts are
  reported separately. Do not call an uncorrected best-Sharpe cell a discovery.
- Record weights and cap checks, IC (unchanged by allocation), Sharpe, CAGR,
  drawdown, turnover, realized volatility and concentration. Compare to equal
  weight explicitly: a simpler weighting rule could work mainly by staying close
  to equal weight rather than extracting better signal.

## Outputs

New scripts, tests, plans and `results_training_windows/`, `results_simple_allocation/`
only, on `vv_tmp`. Generate Chinese reports and figures suitable for discussing
or adding a backup slide. Raw course data and checkpoints stay ignored.
