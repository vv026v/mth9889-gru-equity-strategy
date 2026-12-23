# Reproducibility check

Checked on 22 December 2026 (macOS arm64). Short version: every analysis that reads saved outputs reproduces exactly; anything that retrains a neural network reproduces exactly only in the same software environment. The qualitative conclusions do not change across environments, but individual Sharpe ratios can move by 0.05 to 0.13.

## What reproduces exactly (identical or same to the precision checked)

| Check | Command | Result |
|---|---|---|
| Integrity audit of the committed main results | `python scripts/verify_results.py` | PASS |
| Signal diagnostics (no retraining) | `python scripts/diagnose_signal.py` | identical |
| Sector-matched control | `python scripts/run_sector_control.py` | identical; built-in validation passes |
| Combination, EMA, sensitivity summaries | `scripts/summarize_*.py` | numbers match the earlier documents |
| Autoencoder / risk-model study, same environment | `python scripts/run_covariance.py` | max difference 0.0 |
| Current code versus code at the time the main results were committed (`13cbbd7`), same environment | `python scripts/run_experiment.py` | same net Sharpe (to 3 decimals) for all 13 strategies |
| Unit tests | `python -m pytest -q` | 54 pass |

The last line of the middle block matters: the ablation and risk-model additions and the merged studies did not change the default pipeline.

## What depends on the environment

`results/` was produced by the GitHub Actions workflow (Linux, torch 2.3.1 CPU, `requirements-lock.txt`). Re-running `scripts/run_experiment.py` on macOS arm64 with the same pinned package versions gives different numbers, because the neural networks and the XGBoost ensemble are not bit-reproducible across platforms. Net Sharpe, committed run versus the pinned macOS rerun:

| Strategy | Committed (Linux) | Rerun (macOS, pinned) |
|---|---:|---:|
| ML ensemble | 0.131 | 0.121 |
| MLP, 3 seeds | 0.176 | 0.197 |
| GRU 12w, 3 seeds | 0.205 | 0.182 |
| GRU + ML blend | 0.126 | 0.116 |
| GRU 4w, seed 42 | 0.249 | 0.117 |
| GRU 12w, seed 42 | 0.255 | 0.248 |
| Equal weight / minimum variance / market | 0.422 / 0.355 / 0.703 | 0.422 / 0.355 / 0.703 |

Equal weight, minimum variance and the market do not involve training and match exactly. The ordering that the report rests on is the same in both runs: no learned model beats equal weight, and the differences between the learned models are small next to their uncertainty. Single-seed results move the most (up to 0.13 in Sharpe), which is another reason the reports use 3-seed ensembles and do not rank individual seeds.

The ablation and risk-model results in `results_ablation_risk/` were produced with the `gru_test` conda environment (torch 2.15, scikit-learn 1.9.1, xgboost 3.4.2, numpy 1.26.4, pandas 2.2.3, cvxpy 1.5.3). Re-running `run_covariance.py` in that environment reproduces them exactly. In the pinned torch 2.3.1 environment the autoencoder likelihoods move by up to 3.5% and portfolio Sharpe ratios by up to 0.065.

## To reproduce

- Same numbers as `results/`: run the GitHub Actions workflow (**Actions → Run equity research**), which uses the pinned Linux environment.
- Same numbers as `results_ablation_risk/`: use an environment with the versions above.
- On any other machine, expect the pattern above, not the digits.
