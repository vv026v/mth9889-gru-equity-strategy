# Sources for the three additional-experiment slides

These slides summarize completed exploratory experiments. No models were retrained and no new backtests were run for this presentation edit. All comparisons use the same 107 test holding periods. PDF pages 15–17 / printed pages 14/23–16/23 are provisionally assigned to Luwei.

## Training history

- Source: `../results_combinations/all_in_one.csv`, original-optimizer rows for 1/3/5 years; detailed design and tests in `../results_training_windows/REPORT.md`.
- All histories were rerun in one environment. The local 3-year GRU Sharpe is 0.182, whereas the saved main value is 0.205. The latter is not the training-history control.
- 52/156/260 mature-label windows include the fixed 26-week validation period and purge. The initial 1-year training split is only 25 weeks; the 5-year window initially has 251 usable weeks. GRU sequence length remains 12 weeks.
- The slide omits EMA and directly tests the 1-year versus 3-year improvement. Sharpe difference +0.0800 has a 95% interval [−0.0203, +0.2644]. Rank IC difference +0.02185 has a 95% interval [−0.00048, +0.04294], raw p=0.05147 and Holm p=0.10295. Neither is confirmed at 5%.
- Updated paired tests: `../results_training_windows/history_difference_tests.csv` and `HISTORY_DIFFERENCE_TESTS.md`; reproducible with `../scripts/test_training_history_differences.py`. The script recomputes weekly Rank IC from saved predictions and exactly reproduces the original mean-return and Sharpe intervals. It uses 8-week circular blocks, 2,000 draws, seed 42. Holm applies separately to IC and mean returns, across two GRU contrasts (1/5 years against 3 years); four ML/MLP comparisons form a secondary family. Sharpe has a direct confidence interval; the mean-return p-value is not a Sharpe p-value.
- One-year versus three-year GRU annual mean-return difference is +2.12 percentage points, 95% interval [−0.71, +5.10], Holm p≈0.324. No established monotonic recency benefit or model-by-history interaction.

## Portfolio construction

- First three rows: `../results_simple_allocation/performance.csv`, using fixed saved main predictions. Within each row only the allocation rule changes.
- Fourth row: `../results_combinations/all_in_one.csv`, 1-year GRU. It is a different training run, explicitly labeled.
- Rank weights are proportional to ranks 1…N; score weights are proportional to clipped cross-sectional z-scores +3.01. Both retain the 2% stock cap, 25% sector cap, fully invested long-only budget and costs. Implementation: `../src/equity/simple_allocation.py`.
- Cap comparison: `../results_ablation_risk/covariance_cap4/performance.csv` and `covariance_cap5/performance.csv`, `gru_12w_ens` with `ledoit_wolf`. Saved main GRU scores are fixed. The values are 0.205, 0.279, 0.390 at 2%, 4%, 5% respectively.
- Cap changes and alternative allocation rules are separate experiments. No combined 1-year × rank × 5%-cap result is asserted.
- Equal-weight Sharpe remains 0.422. Original-model score changes and constraint changes should not be credited exclusively to GRU predictive skill.

## Best explored combination versus equal weight

- Performance: `../results_combinations/all_in_one.csv` and `../results_combinations/vs_fixed_baselines.csv`, setting `1y_uniform`, allocation `rank_proportional`, baseline `equal_weight`.
- Net annual mean-return difference +0.66 percentage points; individual 95% interval [−3.38, +4.56] points; Holm p=1.00 within 12 GRU configurations versus equal weight. Bootstrap: 8-week blocks, 2,000 draws. The interval is not a CAGR difference and is not a simultaneous interval.
- The archived diagnostic rows are in `data/additional_holdings.csv`. The sector-matched control is now reproducible with `python scripts/run_sector_control.py` from the repository root. [Instructions and results](../results_sector_control/README.md) provide the weekly weights, returns and paired tests; they reproduce the original local holdings study. The narrative is also in `../docs/experiment_explanation/EXPERIMENT_AND_CONCLUSIONS.md`.
- Weight overlap = sum of minimum weights; it is not the fraction of return explained. Rank-proportional allocation mechanically has high overlap with equal weight.
- The sector-only control preserves GRU sector weights and equal-weights within each sector. Its Sharpe is 0.442, versus 0.437 for the GRU; their difference is not significant. This checks within-sector tilts, not the value of sector selection.
- The configuration was selected after looking at this test period. Multiple-comparison correction within a reported family does not remove selection across repeated research rounds.

## Original member sections restored

Original slide text, plots and speaker notes are taken from main commit `830e803a38ef9f885f42382915a26fe355ca7999` (Hongjun Ding, 2026-12-22). This includes Rose Lin's latest presentation update `057b532` from the same day; the separate Rose branch is older.

After restoration, all 21 original frames in `body.tex` matched that source apart from layout. The user subsequently approved a narrow wording change to the opening and final summary: original models trail equal weight; tuning improves some backtests, but performance depends on the configuration and the best explored strategy has no statistically confirmed incremental return advantage. Hongjun's five content frames and all six speaker notes match exactly. All original figure files match byte for byte. Restored content includes the opening, original results, ablations, diagnostics, autoencoder methods/results, final conclusions and backup.

Apart from the approved opening/final-summary wording above, retained changes to member sections are presentation layout: right-hand presenter/page footer on main slides, page numbers only on backup slides, separate main/backup numbering, matching section dividers and shrinking dense frames to fit the footer. The setup divider omits MTH9889 as previously requested. The three additional experiment slides remain a separate block. Their qualification is reflected only in the opening and final summary; the member-authored experiment pages remain unchanged. Original handoff wording is retained verbatim.
