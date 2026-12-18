"""Run an entire walk-forward experiment without interactive decisions."""
from pathlib import Path
from dataclasses import replace
import json
import platform
import time
import warnings
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from .config import Config
from .data import load_panel, make_sequences, training_dates
from .models import fit_classical, classical_predict, fit_neural, neural_predict
from .portfolio import covariance_annual, optimize, portfolio_step, standardize_scores
from .metrics import performance, paired_bootstrap, holm_adjust


def chronological_split(panel, available, validation_weeks):
    validation = available[-validation_weeks:]
    train = available[:-validation_weeks]
    # A training target must have matured before the first validation signal.
    train = train[panel.exit_dates[train] <= panel.dates[validation[0]]]
    return train, validation


def run(root: Path, config=Config(), smoke=False):
    started = time.perf_counter()
    if smoke:
        config = replace(config, test_end="2018-11-23", max_epochs=2,
                         sequence_lengths=(4, 12), seeds=(42,), bootstrap_samples=99)
    output = root / ("results_smoke" if smoke else "results")
    output.mkdir(exist_ok=True)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    print("Loading and auditing course data...", flush=True)
    panel = load_panel(root / "data", config)
    sequences, masks = {}, {}
    for length in config.sequence_lengths:
        sequences[length], masks[length] = make_sequences(panel, length)
    # All comparisons use the same eligible stock/date rows, including ablations.
    common = masks[max(config.sequence_lengths)]
    test_ids = np.flatnonzero((panel.dates >= config.test_start) &
                             (panel.dates <= config.test_end) & ~panel.exit_dates.isna())
    if not len(test_ids):
        raise ValueError("No evaluable test dates")
    configs = [("mlp", 1, 42, "mlp")]
    configs += [(f"gru_{k}w_seed42", k, 42, "gru") for k in config.sequence_lengths]
    configs += [(f"gru_{config.primary_sequence}w_seed{s}", config.primary_sequence, s, "gru")
                for s in config.seeds if s != 42]
    primary = f"gru_{config.primary_sequence}w_seed42"
    pred_names = ["elasticnet", "random_forest", "xgboost", "ml_ensemble"] + [c[0] for c in configs]
    predictions = {name: np.full((len(test_ids), len(panel.tickers)), np.nan) for name in pred_names}
    logs, curves, audits = [], [], []
    scales = np.zeros(len(test_ids))
    for step, t in enumerate(test_ids):
        signal = panel.dates[t]
        if step % config.refit_weeks == 0:
            available = training_dates(panel, t, config)
            train_dates, val_dates = chronological_split(panel, available, config.validation_weeks)
            if len(train_dates) < 80:
                raise ValueError("Insufficient historical training dates")
            train_mask = common[train_dates] & np.isfinite(panel.y[train_dates])
            val_mask = common[val_dates] & np.isfinite(panel.y[val_dates])
            yt = panel.y[train_dates][train_mask]
            yv = panel.y[val_dates][val_mask]
            if len(yt) < 1000 or len(yv) < 100:
                raise ValueError("Insufficient training or validation rows")
            classical, info = fit_classical(panel.x[train_dates][train_mask], yt,
                                           panel.x[val_dates][val_mask], yv)
            logs.append({"refit_date": str(signal.date()), "model": "ml_ensemble", **info})
            train_residual = panel.residual[train_dates].copy()
            train_residual[~train_mask] = np.nan
            scale = float(np.nanmedian(np.nanstd(train_residual, axis=1)))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid historical expected-return calibration")
            audits.append({"refit_date": str(signal.date()),
                           "train_first_signal": str(panel.dates[train_dates[0]].date()),
                           "train_last_signal": str(panel.dates[train_dates[-1]].date()),
                           "train_latest_label_exit": str(panel.exit_dates[train_dates].max().date()),
                           "validation_first_signal": str(panel.dates[val_dates[0]].date()),
                           "validation_last_signal": str(panel.dates[val_dates[-1]].date()),
                           "validation_latest_label_exit": str(panel.exit_dates[val_dates].max().date()),
                           "train_samples": len(yt), "validation_samples": len(yv),
                           "weekly_residual_scale": scale})
            fitted = {}
            print(f"Refit {signal.date()}: {len(yt)} train / {len(yv)} validation rows", flush=True)
            for name, length, seed, kind in configs:
                array = panel.x[:, :, None, :] if kind == "mlp" else sequences[length]
                model, info = fit_neural(array[train_dates][train_mask], yt,
                                         array[val_dates][val_mask], yv, config, kind, seed)
                fitted[name] = model
                for row in info.pop("history"):
                    curves.append({"refit_date": str(signal.date()), "model": name, **row})
                logs.append({"refit_date": str(signal.date()), "model": name, **info})
                torch.save(model.state_dict(), checkpoints / f"{name}.pt")
                print(f"  {name}: epoch {info['best_epoch']}, val MSE {info['validation_mse']:.4f}, "
                      f"{info['seconds']:.1f}s", flush=True)
            # Save partial progress even if a later refit fails.
            pd.DataFrame(logs).to_csv(output / "training_log.csv", index=False)
            pd.DataFrame(audits).to_csv(output / "timing_audit.csv", index=False)
        scales[step] = scale
        eligible = common[t]
        preds = classical_predict(classical, panel.x[t, eligible])
        for name, values in preds.items():
            predictions[name][step, eligible] = values
        for name, length, seed, kind in configs:
            array = panel.x[t, eligible, None, :] if kind == "mlp" else sequences[length][t, eligible]
            predictions[name][step, eligible] = neural_predict(fitted[name], array)
    predictions["gru_ml_blend"] = np.stack([
        0.5 * standardize_scores(a) + 0.5 * standardize_scores(b)
        for a, b in zip(predictions[primary], predictions["ml_ensemble"])])
    pd.DataFrame(curves).to_csv(output / "learning_curves.csv", index=False)
    print("Training complete. Running portfolios and statistical comparisons...", flush=True)
    traded = ["ml_ensemble", "mlp"] + [c[0] for c in configs if c[3] == "gru"] + ["gru_ml_blend"]
    previous = {name: np.zeros(len(panel.tickers)) for name in traded}
    backtests, weights_rows, pred_rows = [], [], []
    risk_audit = []
    for step, t in enumerate(test_ids):
        # Every eligibility decision uses signal-time information only.
        past = panel.weekly_returns.iloc[max(0, t-51):t+1]
        eligible = common[t] & np.isfinite(past.to_numpy()).all(axis=0)
        active = np.flatnonzero(eligible)
        covariance = covariance_annual(past.iloc[:, active].to_numpy())
        risk_audit.append({"signal_date": str(panel.dates[t].date()),
                           "eligible": len(active), "min_cov_eigenvalue": np.linalg.eigvalsh(covariance).min()})
        for name in traded:
            w_active = optimize(predictions[name][step, active], covariance,
                                np.asarray(panel.sectors)[active].tolist(), scales[step], config)
            w = np.zeros(len(panel.tickers)); w[active] = w_active
            net, gross, turnover, cost, drifted = portfolio_step(
                previous[name], w, panel.holding_returns[t], panel.rf[t], config.cost_bps,
                terminal=step == len(test_ids)-1)
            previous[name] = drifted
            backtests.append({"strategy": name, "signal_date": panel.dates[t],
                              "entry_date": panel.entry_dates[t], "exit_date": panel.exit_dates[t],
                              "return": net, "gross_return": gross, "rf": panel.rf[t],
                              "turnover": turnover, "cost_fraction": cost})
            for j in active:
                weights_rows.append({"strategy": name, "signal_date": panel.dates[t],
                                     "ticker": panel.tickers[j], "weight": w[j]})
        backtests.append({"strategy": "market_benchmark", "signal_date": panel.dates[t],
                          "entry_date": panel.entry_dates[t], "exit_date": panel.exit_dates[t],
                          "return": panel.market[t], "gross_return": panel.market[t], "rf": panel.rf[t],
                          "turnover": 0, "cost_fraction": 0})
        for name, values in predictions.items():
            for j in active:
                pred_rows.append({"model": name, "signal_date": panel.dates[t], "ticker": panel.tickers[j],
                                  "prediction": values[step, j], "target": panel.y[t, j],
                                  "realized_residual": panel.residual[t, j]})
    bt = pd.DataFrame(backtests)
    metrics = []
    for name, g in bt.groupby("strategy", sort=False):
        metrics.append({"strategy": name, **performance(g["return"], g.rf, g.turnover)})
    metric_df = pd.DataFrame(metrics).set_index("strategy")
    bt.to_csv(output / "backtest.csv", index=False)
    metric_df.to_csv(output / "performance.csv")
    pd.DataFrame(weights_rows).to_csv(output / "weights.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(risk_audit).to_csv(output / "risk_audit.csv", index=False)
    panel.universe.to_csv(output / "universe.csv")
    signal_stats = []
    for name, g in pd.DataFrame(pred_rows).groupby("model", sort=False):
        ics = g.groupby("signal_date").apply(lambda d: spearmanr(d.prediction, d.target).statistic)
        signal_stats.append({"model": name, "mean_rank_ic": ics.mean(),
                             "ic_std": ics.std(), "positive_ic_fraction": (ics > 0).mean(),
                             "mse": np.mean((g.prediction-g.target)**2)})
    pd.DataFrame(signal_stats).to_csv(output / "signal_metrics.csv", index=False)
    baseline = bt[bt.strategy == "ml_ensemble"].reset_index(drop=True)
    significance = []
    for name in ("mlp", primary, "gru_ml_blend"):
        candidate = bt[bt.strategy == name].reset_index(drop=True)
        significance.append({"strategy": name, **paired_bootstrap(
            candidate["return"], baseline["return"], baseline.rf,
            samples=config.bootstrap_samples, block=config.bootstrap_block_weeks)})
    sig = pd.DataFrame(significance)
    sig["holm_p_value"] = holm_adjust(sig.mean_p_value)
    sig.to_csv(output / "significance.csv", index=False)
    # Cost sensitivity holds predictions and target weights fixed, isolating cost impact.
    sensitivity = []
    for name in ("ml_ensemble", primary, "gru_ml_blend"):
        g = bt[bt.strategy == name]
        for bps in (0, 10, 25, 50):
            # Reconstruct ordinary turnover separately from terminal liquidation.
            turn = g.turnover.to_numpy().copy()
            turn[-1] -= 1.0
            r = (1-turn*bps/10000)*(1+g.gross_return.to_numpy())-1
            r[-1] = (1+r[-1])*(1-bps/10000)-1
            sensitivity.append({"strategy": name, "cost_bps": bps,
                                **performance(r, g.rf, g.turnover)})
    pd.DataFrame(sensitivity).to_csv(output / "cost_sensitivity.csv", index=False)
    subperiods = []
    for name in ("ml_ensemble", primary, "gru_ml_blend", "market_benchmark"):
        g = bt[bt.strategy == name]
        for label, mask in [("pre_2020", g.signal_date < "2020-01-01"),
                            ("2020", g.signal_date >= "2020-01-01")]:
            h = g[mask]
            if len(h) > 2:
                subperiods.append({"strategy": name, "period": label,
                                   **performance(h["return"], h.rf, h.turnover)})
    pd.DataFrame(subperiods).to_csv(output / "subperiods.csv", index=False)
    diagnostics = {**panel.diagnostics, "elapsed_seconds": time.perf_counter()-started,
                   "test_first_signal": str(panel.dates[test_ids[0]].date()),
                   "test_last_signal": str(panel.dates[test_ids[-1]].date()),
                   "first_execution": str(panel.entry_dates[test_ids[0]].date()),
                   "last_exit": str(panel.exit_dates[test_ids[-1]].date()),
                   "test_weeks": len(test_ids), "refits": len(audits),
                   "primary_model": primary, "smoke_test": smoke,
                   "python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__}
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print(metric_df.round(4).to_string(), flush=True)
    print(f"Completed in {diagnostics['elapsed_seconds']:.1f}s; results: {output}", flush=True)
    return output
