# GRU alpha forecasting for a systematic equity strategy

Baruch MFE MTH9889 final project: compare a corrected traditional ML ensemble,
an MLP, GRU window/seed ablations, and a fixed GRU–ML blend under identical
walk-forward execution, risk constraints and transaction costs.

**Status:** the complete cloud experiment succeeded, including 12 integrity tests,
9 walk-forward refits, 107 out-of-sample holding periods, result checks, and an
executed notebook. Numerical results are saved and reproducible from the pinned data.

| Strategy | Net CAGR | Net Sharpe |
|---|---:|---:|
| Corrected ML ensemble | 4.96% | 0.265 |
| MLP control | 11.38% | 0.477 |
| Primary 12-week GRU | 7.42% | 0.342 |
| Fixed GRU–ML blend | 4.85% | 0.263 |

The primary GRU's improvement is **not statistically significant** after the
planned multiple-comparison adjustment (mean-return Holm p = 0.677). Seed
sensitivity and the stronger MLP control do not establish a robust benefit from
recurrence. Read the full report for uncertainty and data limitations.

## Read the deliverables

- [Executed enhanced notebook](notebooks/systematic_equity_strategy_enhanced.ipynb)
- [Full report](results/REPORT.md)
- [中文结果速读](results/SUMMARY_ZH.md)
- [中文项目说明与答辩准备](docs/PROJECT_GUIDE_ZH.md)
- [Assignment](docs/assignment.md)
- [Original course notebook](notebooks/original_systematic_equity_strategy.ipynb)
- [Data provenance and hashes](data_manifest.json)

Evaluation: 2018-11-05 to 2020-11-23; 100 fixed formation-period-selected stocks.

## Reproduce

Python 3.11 is recommended. In a virtual environment:

```bash
pip install -r requirements-lock.txt -e '.[test]'
python scripts/fetch_data.py
python -m pytest -q
python scripts/run_experiment.py
python scripts/verify_results.py
```

For a small integration check, use `python scripts/run_experiment.py --smoke`
and `python scripts/verify_results.py results_smoke`. Smoke outputs are not
final research evidence and are not committed.

On GitHub, open **Actions → Run equity research → Run workflow**. The standard
Linux runner executes independently of the local computer, verifies outputs,
uploads an artifact, and commits the report/notebook/results to this repository.
It has a two-hour timeout, prevents concurrent duplicate runs, and does not
provision paid external compute. Normal GitHub Actions account quotas apply.

## Design fixed before evaluation

- Top 100 average-share-volume stocks selected from 2013 only, fixed thereafter.
- 21 features, Friday signals, next-trading-day-close execution.
- Realized holding-period FF residual labels, admitted only after maturity.
- 156-week rolling history; final 26 dates for chronological validation with purge.
- Quarterly refitting; weekly trading; 12-week GRU/seed 42 is primary.
- Window ablations 4/12/26; GRU robustness seeds 42/7/2026.
- Annualized Ledoit–Wolf risk, long-only, 2% stock cap, 25% sector cap.
- Full-universe drifted turnover, 10-bps costs, initial and terminal trades.
- Paired block-bootstrap intervals and Holm-adjusted planned mean-return tests.

The course's historical rolling-alpha label, covariance API/frequency handling,
cost accounting, and metric formulas are corrected uniformly across models.
The project compares corrected baseline **model families**, not the original
notebook's exact reported performance. The portfolio comparison holds one
mean–variance optimizer fixed rather than selecting among objectives on test data.

## Limitations and attribution

Supplied stock membership and sectors are not point-in-time data; survivorship
bias remains. A short 2018–2020 evaluation cannot establish a persistent edge.
Review both significant and nonsignificant findings and do not choose the best
test seed/window as a validated winner. This is a course research experiment.

Course assignment and baseline: Oualid Missaoui,
[DLinFinance-BaruchMFE2026](https://github.com/omroot/DLinFinance-BaruchMFE2026),
commit `5e769a452bd9e9b09a8d38986d250093e8643e81`.
Original notebook source is preserved with saved outputs cleared. Materials are
retained with attribution, without asserting a new license
over them. Implementation, tests and report preparation used AI assistance;
the student should understand the work and follow course disclosure rules.
