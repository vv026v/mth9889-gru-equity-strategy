# GRU alpha forecasting for a systematic equity strategy

Baruch MFE MTH9889 final project: does a GRU that reads 12 weeks of feature history rank stocks
better than a tree ensemble or an MLP, once the scores go through a realistic long-only portfolio
with costs? Everything runs walk-forward with leakage-aware timing on 100 stocks, November 2018 to
November 2020 (107 weekly holding periods, 9 refits).

**`main` holds the v2 pipeline** (the v1 reference run is kept in `results/v1_original_spec/`). A review of the v1 outputs found that the portfolio
optimizer was saturated, the ElasticNet was constant half the time, the neural nets were early-stopping
on noise, and there was no naive benchmark. v2 fixes the measurement and keeps the data, universe,
features, label and timing unchanged. The v2 design was committed and pushed (`249c6bd`) before the v2
experiment was run, then run once.

## Results (v2, after 10 bps costs)

| Strategy | Net CAGR | Net Sharpe | Max drawdown |
|---|---:|---:|---:|
| ML ensemble (baseline) | 1.39% | 0.131 | −40.2% |
| MLP, 3-seed | 2.66% | 0.176 | −37.6% |
| **GRU 12w, 3-seed (primary)** | **3.46%** | **0.205** | −35.8% |
| GRU + ML blend | 1.39% | 0.126 | −37.9% |
| Equal weight, same 100 stocks | 9.93% | 0.422 | −39.2% |
| Minimum variance, no alpha | 7.11% | 0.355 | −32.1% |
| Market (Fama–French) | 17.45% | 0.703 | −33.9% |

What the evidence says:

- **The GRU is not distinguishable from the baselines.** GRU vs ML: +1.7% a year, 95% CI −3.1% to
  +7.1%, Holm p = 1.00. MLP vs ML is similar.
- **No learned signal beats doing nothing.** Equal weight and minimum variance beat every model. Each
  signal trails its own zero-alpha portfolio by 3–5% a year (not significant either).
- **The models matched equal weight until 2020, then lost.** Pre-2020 Sharpe: GRU 0.65, equal weight 0.65.
  2020: GRU −0.07, equal weight 0.33. Every learned signal had a negative 2020 Sharpe.
- **The fixes made the test valid, not the strategy better.** v1's numbers (GRU 0.342, MLP 0.477) were
  higher. The 2×2 attribution shows the calibrated portfolio rule, not the new training, accounts for the
  drop: the same v2 signals score 0.36–0.37 under v1's uncalibrated rule. Switching back after seeing the
  test period would be choosing on the test set, so v2 keeps the rule fixed in advance.
- **Robust to the universe definition.** Ranking the 2013 universe by dollar volume instead of share volume
  gives the same picture: GRU 0.14, ML 0.19, equal weight 0.29, minimum variance 0.35.

## Read the deliverables

- [Executed notebook (v2)](notebooks/systematic_equity_strategy_enhanced.ipynb)
- [Full report (v2)](results/REPORT.md), with the v1 → v2 change table, attribution and robustness
- [Results at a glance](results/SUMMARY.md) · [Project guide and defense preparation](docs/PROJECT_GUIDE.md)
- [Assignment](docs/assignment.md) · [Original course notebook](notebooks/original_systematic_equity_strategy.ipynb)
- [v1 reference run](results/v1_original_spec/) · [Dollar-volume robustness run](results/robustness_dollar_volume/)
- [Data provenance and hashes](data_manifest.json)

## What v2 changed

| v1 problem | v2 change |
|---|---|
| Uncalibrated alphas (~150%/yr per 1σ score) saturated the 2% caps; the risk model did nothing | Grinold–Kahn alpha = IC × residual vol × score, IC prior 0.05 (sensitivity: 0.02, 0.10, v1 scaling) |
| No naive benchmark | Equal-weight and zero-alpha minimum-variance portfolios, same caps/dates/costs; a second test family |
| ElasticNet selected an all-zero fit in 5 of 9 refits | Penalty chosen by validation rank IC; ensemble averages standardized scores |
| Undefined ICs counted as negative | Counted separately; IC t-statistics reported |
| Nets trained on pooled MSE, validation MSE ≈ 1.000 | Within-date correlation (IC) loss on whole dates; early stopping on validation IC |
| One seed decided the primary result | 3-seed GRU (primary) and 3-seed MLP ensembles, seeds fixed in v1 |
| Latest 26 weeks never used for fitting | Refit on all matured labels after selection (audited) |
| Win rate vs zero; turnover inflated by build/liquidation | Win rate vs cash; rebalancing turnover (all trades still charged) |
| CI workflow always pushed to `main` | Pushes to the branch that triggered it |

## Reproduce

Python 3.11. In a virtual environment:

```bash
pip install -r requirements-lock.txt -e '.[test]'
python scripts/fetch_data.py
python -m pytest -q
python scripts/run_experiment.py
python scripts/run_experiment.py --universe dollar_volume --output results/robustness_dollar_volume
python scripts/render_report.py
python scripts/verify_results.py
```

The main run takes about 7 minutes on a laptop CPU. `python scripts/run_experiment.py --smoke` with
`python scripts/verify_results.py results_smoke` is a 20-second integration check (not evidence).

**Windows:** if importing the pipeline crashes with an access violation, the OSQP solver DLL conflicts
with torch. The project solves with Clarabel, so `pip uninstall osqp` fixes it.

On GitHub, **Actions → Run equity research → Run workflow** reruns everything on a Linux runner,
verifies it, and commits the results to the branch you ran it from.

What reproduces exactly, and how far results move across machines and library versions, is in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Additional sensitivity studies

These exploratory experiments preserve the original results and presentation:

- [Combined findings and presentation guidance](docs/SENSITIVITY_FINDINGS.md).
- [Team main walkthrough](docs/MAIN_WALKTHROUGH.md): the team's existing
  work at `057b532`, excluding the new sensitivity studies.
- **Training × allocation combinations:** four saved training configurations, three
  allocation rules, and matched ML/MLP/GRU comparisons.
  [Findings](docs/COMBINATION_FINDINGS.md), [all results](results_combinations/REPORT.md),
  [design](docs/COMBINATION_STUDY_PLAN.md). Run `python scripts/run_combination_study.py`
  then `python scripts/summarize_combinations.py`.
- **Exponential training-date weights:** one- and three-year histories, uniform weights
  versus 13- and 26-week half-lives, fixed validation and portfolio rules.
  [Findings](docs/EMA_FINDINGS.md), [full results](results_ema_training/REPORT.md),
  [design](docs/EMA_STUDY_PLAN.md). Run `python scripts/run_ema_study.py` followed by
  `python scripts/summarize_ema_study.py`.

- **Training-history caps:** 52 / 156 / 260 matured weeks, with the same 26-week
  validation block, 12-week GRU input, seeds, alpha calibration and portfolio rule.
  [Report](results_training_windows/REPORT.md).
- **Simple allocations:** rank-proportional and shifted-score-proportional weights
  compared with mean-variance on the same saved main signals, caps and costs.
  [Report](results_simple_allocation/REPORT.md).
- **Sector-matched control used in the PPT:** retain the best GRU's sector weights
  and equal-weight stocks within each sector. Run `python scripts/run_sector_control.py`;
  [reproduction instructions and results](results_sector_control/README.md) include
  the 0.442 versus 0.437 Sharpe comparison, weekly holdings and paired tests.
- [Design and caveats](docs/WINDOW_ALLOCATION_STUDY_PLAN.md).

Run `python scripts/run_sensitivity_study.py --part histories` or `--part allocations`.
The 5-year variant starts with 251 eligible weeks at the first refit, then 260;
the 1-year variant has 25 initial training weeks plus 26 validation weeks and a
purge gap, before refitting on all 52 matured weeks. These are not unseen-test
confirmatory results.

## GRU ablations and risk models

GRU ablations (feature groups, loss, refit, permuted-label control, random-score null) and a
conditional-autoencoder factor covariance compared with sample, Ledoit-Wolf and PCA risk models.
Read [results_ablation_risk/REPORT.md](results_ablation_risk/REPORT.md). Reproduce with
`python scripts/run_ablations.py --seeds 5` and `python scripts/run_covariance.py`.

## Why the GRU did not help (diagnostics)

Why neither memory (GRU) nor nonlinearity (trees, MLP) beat a linear model or equal weight: the features
carry a tiny signal (best IC 0.034, about 0.1% of next-week variance), they already summarize the history a
GRU would read (median week-to-week rank correlation 0.95), the strongest relationships changed sign in
2020, and a long-only 2%-capped book on 100 names leaves a 107-week test unable to see an edge this small
(GRU vs ML t ≈ 0.7; about 17 years of data for t = 2). Read
[results_diagnostics/REPORT.md](results_diagnostics/REPORT.md); reproduce with
`python scripts/diagnose_signal.py` (a few minutes, no retraining).

## Design fixed before evaluation

- Top 100 average-share-volume stocks from 2013 only, frozen; 21 features at Friday close; trade at the next
  trading day's close; FF5-residual labels admitted only after maturity.
- 156-week rolling history, last 26 for validation with a purge gap, quarterly refits, weekly trading.
- Ledoit–Wolf risk, long-only, ≤2% per stock, ≤25% per sector, 10 bps per unit traded, drifted-weight turnover.
- Paired circular block bootstrap (8-week blocks) and Holm adjustment within each planned family.

## Limitations and attribution

The supplied stock list is today's constituents (survivorship bias); sectors are static; a two-year
crisis-heavy test cannot establish a persistent edge. v2 was designed after the v1 test results were
known, so v1 → v2 is not a clean out-of-sample comparison.

Course assignment and baseline: Oualid Missaoui,
[DLinFinance-BaruchMFE2026](https://github.com/omroot/DLinFinance-BaruchMFE2026),
commit `5e769a452bd9e9b09a8d38986d250093e8643e81`. Original materials are retained with attribution.
v1 and v2 were prepared with AI assistance; disclose assistance according to course rules.
