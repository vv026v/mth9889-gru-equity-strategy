# Sources for the three additional-experiment slides

These slides summarize completed exploratory experiments. No models were retrained and no new backtests were run for this presentation edit. All comparisons use the same 107 test holding periods. PDF pages 13–15 / printed pages 12/21–14/21 are provisionally assigned to Luwei.

## Training history

- Source: `../results_combinations/all_in_one.csv`, original-optimizer rows for 1/3/5 years; detailed design and tests in `../results_training_windows/REPORT_ZH.md`.
- All histories were rerun in one environment. The local 3-year GRU Sharpe is 0.182, whereas the saved main value is 0.205. The latter is not the training-history control.
- 52/156/260 mature-label windows include the fixed 26-week validation period and purge. The initial 1-year training split is only 25 weeks; the 5-year window initially has 251 usable weeks. GRU sequence length remains 12 weeks.
- The slide omits EMA and directly tests the 1-year versus 3-year improvement. Sharpe difference +0.0800 has a 95% interval [−0.0203, +0.2644]. Rank IC difference +0.02185 has a 95% interval [−0.00048, +0.04294], raw p=0.05147 and Holm p=0.10295. Neither is confirmed at 5%.
- Updated paired tests: `../results_training_windows/history_difference_tests.csv` and `HISTORY_DIFFERENCE_TESTS_ZH.md`; reproducible with `../scripts/test_training_history_differences.py`. The script recomputes weekly Rank IC from saved predictions and exactly reproduces the original mean-return and Sharpe intervals. It uses 8-week circular blocks, 2,000 draws, seed 42. Holm applies separately to IC and mean returns, across two GRU contrasts (1/5 years against 3 years); four ML/MLP comparisons form a secondary family. Sharpe has a direct confidence interval; the mean-return p-value is not a Sharpe p-value.
- One-year versus three-year GRU annual mean-return difference is +2.12 percentage points, 95% interval [−0.71, +5.10], Holm p≈0.324. No established monotonic recency benefit or model-by-history interaction.

## Portfolio construction

- First three rows: `../results_simple_allocation/performance.csv`, using fixed saved main predictions. Within each row only the allocation rule changes.
- Fourth row: `../results_combinations/all_in_one.csv`, 1-year GRU. It is a different training run, explicitly labeled.
- Rank weights are proportional to ranks 1…N; score weights are proportional to clipped cross-sectional z-scores +3.01. Both retain the 2% stock cap, 25% sector cap, fully invested long-only budget and costs. Implementation: `../src/equity/simple_allocation.py`.
- Cap comparison: `../results_rose/covariance_cap4/performance.csv` and `covariance_cap5/performance.csv`, `gru_12w_ens` with `ledoit_wolf`. Saved main GRU scores are fixed. The values are 0.205, 0.279, 0.390 at 2%, 4%, 5% respectively.
- Cap changes and alternative allocation rules are separate experiments. No combined 1-year × rank × 5%-cap result is asserted.
- Equal-weight Sharpe remains 0.422. Original-model score changes and constraint changes should not be credited exclusively to GRU predictive skill.

## Best explored combination versus equal weight

- Performance: `../results_combinations/all_in_one.csv` and `../results_combinations/vs_fixed_baselines.csv`, setting `1y_uniform`, allocation `rank_proportional`, baseline `equal_weight`.
- Net annual mean-return difference +0.66 percentage points; individual 95% interval [−3.38, +4.56] points; Holm p=1.00 within 12 GRU configurations versus equal weight. Bootstrap: 8-week blocks, 2,000 draws. The interval is not a CAGR difference and is not a simultaneous interval.
- The archived diagnostic rows are in `data/additional_holdings.csv`. They were copied from the completed local holdings study: `mth9889-holdings-diagnostic/holdings_comparison.csv` and `sector_only_metrics.csv`. The narrative is also in `../docs/experiment_explanation/实验与结论说明.md`.
- Weight overlap = sum of minimum weights; it is not the fraction of return explained. Rank-proportional allocation mechanically has high overlap with equal weight.
- The sector-only control preserves GRU sector weights and equal-weights within each sector. Its Sharpe is 0.442, versus 0.437 for the GRU; their difference is not significant. This checks within-sector tilts, not the value of sector selection.
- The configuration was selected after looking at this test period. Multiple-comparison correction within a reported family does not remove selection across repeated research rounds.

## Presentation changes

The alpha-model narrative follows Hongjun's signal diagnostics: weak average predictive signals, large week-to-week noise, and signs of changing feature relationships. The original GRU's mean Rank IC is 0.019319 and its weekly standard deviation is 0.194890 (`../results/signal_metrics.csv`). Five of six selected historically strong features reverse mean-IC sign in 2020 versus the long pre-test history (`../results_diagnostics/REPORT.md` and `feature_ic_by_period.csv`). These short-period estimates are individually noisy; this is not proof of a structural break in the model's IC, or a causal explanation of every outcome. Rank IC squared is not treated as return R-squared.

The existing additional experiments address this core question: does recent training history establish stronger predictions, and do better allocations establish an incremental model advantage? Their uncertain gains are consistent with the diagnostics but do not independently prove weak or unstable signals. Portfolio construction sensitivity remains a secondary finding: returns can improve with identical predictions. Confidence intervals and corrected p-values describe uncertainty about gains; nonsignificance alone does not prove instability, zero skill or universal ineffectiveness. No experiments were added or rerun for this narrative revision.

Printed slide 14/21 links this conclusion to two controls: the best explored GRU versus equal weight, and the GRU versus a portfolio retaining its sector weights but removing within-sector stock tilts. Weight overlap and return correlation remain in the speaker notes as context rather than headline evidence. A highly correlated strategy can still possess alpha; correlation is not used to dismiss predictive skill.

Original results and signal diagnostics are labeled as the original setup, so the new 1-year/rank numbers are not mixed with them. The diagnostics no longer interpret squared rank IC as return R-squared. The original universe and full cap/risk sensitivity pages remain in backup; the cap summary is also shown in the new main slide. No numerical experiment results changed in this narrative edit.

The opening preserves the original three-part structure: equal-weight benchmark, GRU versus shuffled-label signal evidence, and the autoencoder risk-forecast result. The final summary likewise retains the original four themes (memory, benchmarks, risk forecasts, sound evaluation). Added experiments supplement those conclusions. Autoencoder method and result slides remain intact; signal diagnostics are not a replacement for the risk-model contribution.

## How the original experiments support the conclusions

- **Ablations are primary evidence about learned signal, not just an appendix.** `../src/equity/ablation.py` shuffles labels across stocks within each training/validation date, retaining each date's label distribution. The five-seed full model has IC 0.019643 versus 0.014612 for this control; the paired difference has t=-0.273. Removing each of five feature groups or changing to MSE produces paired IC |t| no larger than 1.45 (`../results_rose/ablation/signal_ablation.csv`). This does not establish a reliable benefit from those changes; intervals for individual IC means are not pairwise tests.
- **Portfolio null controls reinforce the distinction between Sharpe and learned signal.** Nine of twenty random-score portfolios beat the five-seed full GRU's Sharpe of 0.121647 (`../results_rose/ablation/random_null_summary.csv`). Printed slide 16 now shows this result alongside the IC controls. This is a descriptive comparison, not a formal p-value. Do not compare this 45% figure with the three-seed main Sharpe of 0.205.
- **Diagnostics characterize the difficulty; they do not identify a unique cause.** Weak mean IC and large weekly variation support the weak/noisy characterization. Selected feature sign changes suggest time variation, while input persistence explains why sequence inputs may repeat existing information. None proves that all observed performance changes are caused by one mechanism.
- **The extra experiments test alternative explanations.** Training history has no confirmed improvement; fixed-prediction allocation changes materially alter backtest returns. Neither the best explored combination nor its within-sector stock tilts has a confirmed incremental advantage in the reported comparisons. This supplements rather than replaces the original ablations.
- **Risk forecasting is a separate positive contribution.** Autoencoder likelihood gains of 0.12–0.15 per name and improved calibration remain in the opening, method/results pages and final summary. The paired likelihood t-statistics assume independent weeks. The reported minimum Holm p=0.55 applies to portfolio mean-return comparisons, not Sharpe tests (`../scripts/run_covariance.py`). Tight caps and higher turnover are relevant mechanisms, not proof of a unique cause of the unconfirmed portfolio gain.

No experiments, figures or numerical result files were changed for this revision. Main/backup numbering and the original alpha/ablation/risk sections are retained.
