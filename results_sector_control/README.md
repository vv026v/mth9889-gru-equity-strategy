# Additional Experiments: keep sector weights, equal-weight within each sector

This backs the "Same sectors, equal weights within each sector" control in the deck. It adds the reproduction code that previously existed only in the local `analyze_holdings.py`. No model was retrained, no new experiment was run, and no deck number changed.

## Reproduce

From the repository root, after installing the dependencies per the main README:

```bash
# Only if the course data is missing; uses the repository's existing download and hash-check flow.
python scripts/fetch_data.py
python scripts/run_sector_control.py
python -m pytest -q tests/test_sector_control.py
```

If the data lives elsewhere, pass `--data-dir /path/to/course-data`; `--output-dir /path/to/output` writes the reproduction to another directory. The default output is this directory. Prices and metadata are still obtained as described in the [data notes](../data/README.md) and are not republished with this addition.

The input holdings and the original backtest are already in the repository:

- [One-year GRU, rank-allocation holdings](../results_combinations/1y_uniform/rank_proportional/weights.csv.gz)
- [Original backtest of the same experiment](../results_combinations/1y_uniform/rank_proportional/backtest.csv.gz)
- [Archived result summary used in the deck](../slides/data/additional_holdings.csv)

## What it does

For each signal week and each sector, sum the original GRU's stock weights to get the sector total, then divide by the number of stocks in that sector in the fixed universe. The universe is still the original 100 stocks; each week's sector totals are unchanged and stocks within a sector get equal weight. The code aligns holdings by date and ticker, not by CSV row order.

Returns for the 107 holding periods are recomputed with the existing `portfolio_step`: prior holdings drift with prices first, then trade to the new target. The 10 bps one-way cost on traded value includes the initial build and the final liquidation. Average weekly rebalancing turnover follows the project's original convention and excludes the initial build and the last liquidation. The 2% per-stock cap, 25% sector cap and fully invested long-only constraints are kept.

The core transform is in [sector_control.py](../src/equity/sector_control.py). Input alignment, the backtest, the tests and result validation are in [run_sector_control.py](../scripts/run_sector_control.py). The local script's permutation, active-weight scaling and other analyses not used on this slide are not included.

## Results

| Portfolio | CAGR | Sharpe | Avg weekly turnover |
|---|---:|---:|---:|
| Original one-year GRU + rank allocation | 10.4637% | 0.436610 | 12.1861% |
| Plain equal weight | 9.9295% | 0.421739 | 2.7808% |
| GRU sector weights, equal weight within sector | 10.6905% | 0.441887 | 5.8799% |

**Original GRU minus the within-sector equal-weight control:** annualized mean-return difference **−0.2295 percentage points**, 95% interval **[−2.1918, +1.8076]**, two-sided mean-return test **p=0.8196**. Sharpe difference −0.005277, 95% interval [−0.068524, +0.075367]. Neither difference is statistically supported, so it cannot be claimed that the control portfolio is significantly better.

The test follows the original local analysis: 8-week circular block bootstrap on the same weekly index, 2,000 draws, seed 42. `mean_p_value` is an uncorrected p-value for the mean-return difference, not a Sharpe p-value, and the annualized mean-return difference is not a CAGR difference. The CSV also keeps the original paired test of the GRU against plain equal weight. The **Holm p=1.00** on the left of the slide comes from the published [12 GRU configurations versus equal weight comparison](../results_combinations/vs_fixed_baselines.csv), not from re-correcting the two tests here.

The control keeps the model's sector allocation and tests only whether within-sector stock tilts add value; it cannot rule out a contribution from sector selection. The model was picked on the same test period and the sample is short, so this remains an exploratory diagnostic, and "not significant" does not prove zero selection skill.

## Files and checks

- `performance.csv`: metrics for the three portfolios.
- `backtest.csv`: weekly returns, execution dates, costs and turnover for the three portfolios.
- `control_weights.csv.gz`: target weight of every stock each week for the within-sector equal-weight control.
- `sector_weights.csv`: weekly sector totals for the original GRU and the control, to confirm they match.
- `paired_comparisons.csv`: tests of the original GRU minus plain equal weight and minus the within-sector control.
- `validation.json`: input file hashes, date range, constraints and the reproduction check against the archived metrics.

Before writing results the script checks dates and stock order, execution timing, the risk-free rate, weekly sector weights, equal weighting, stock and sector caps, and that the original GRU / plain equal-weight histories reproduce. All performance metrics of the three portfolios must match the archived deck summary within `1e-10`. This tidy-up also checked the control's weekly returns, costs, turnover and both paired tests against the original local analysis, all within `1e-12`.
