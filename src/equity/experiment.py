"""Run an entire walk-forward experiment without interactive decisions."""
from pathlib import Path
from dataclasses import replace
import json
import platform
import time
import numpy as np
import pandas as pd
import torch
from .config import Config
from .data import load_panel, make_sequences, training_dates
from .models import fit_classical, classical_predict, fit_neural, neural_predict
from .portfolio import (covariance_annual, optimize, equal_weight, portfolio_step,
                        weight_profile, _UNSET)
from .signals import score_ensemble, rank_ic_by_date, ic_summary
from .metrics import performance, paired_bootstrap, holm_adjust

BENCHMARKS = ["equal_weight", "min_variance"]


def chronological_split(panel, available, validation_weeks):
    validation = available[-validation_weeks:]
    train = available[:-validation_weeks]
    # A training target must have matured before the first validation signal.
    train = train[panel.exit_dates[train] <= panel.dates[validation[0]]]
    return train, validation


def neural_configs(config):
    p = config.primary_sequence
    configs = [(f"mlp_seed{s}", 1, s, "mlp") for s in config.seeds]
    configs += [(f"gru_{k}w_seed42", k, 42, "gru") for k in config.sequence_lengths]
    configs += [(f"gru_{p}w_seed{s}", p, s, "gru") for s in config.seeds if s != 42]
    return configs


def model_names(config):
    p = config.primary_sequence
    return {"primary": f"gru_{p}w_ens", "mlp": "mlp_ens", "baseline": "ml_ensemble",
            "blend": "gru_ml_blend",
            "mlp_members": [f"mlp_seed{s}" for s in config.seeds],
            "gru_members": [f"gru_{p}w_seed{s}" for s in config.seeds]}


def _groups(dates, mask):
    """Signal-date id of every selected row (rows are date-major)."""
    return np.broadcast_to(np.asarray(dates)[:, None], mask.shape)[mask]


def train_and_predict(panel, config, test_ids, output, checkpoints,
                      minimum_train_weeks=80, fit_configs=None):
    """Default experiment, with explicit hooks for the isolated history-window study.

    Short-window runs can lower the date guard without changing the default experiment;
    sample-count, maturity and purging checks still apply. fit_configs may omit auxiliary
    window models, but must retain the MLP and primary-GRU ensemble members.
    """
    sequences, masks = {}, {}
    for length in config.sequence_lengths:
        sequences[length], masks[length] = make_sequences(panel, length)
    # All comparisons use the same eligible stock/date rows, including ablations.
    common = masks[max(config.sequence_lengths)]
    configs = neural_configs(config) if fit_configs is None else fit_configs
    pred_names = ["elasticnet", "random_forest", "xgboost", "ml_ensemble"] + [c[0] for c in configs]
    predictions = {name: np.full((len(test_ids), len(panel.tickers)), np.nan) for name in pred_names}
    logs, curves, audits = [], [], []
    scales = np.zeros(len(test_ids))
    for step, t in enumerate(test_ids):
        signal = panel.dates[t]
        if step % config.refit_weeks == 0:
            available = training_dates(panel, t, config)
            train_dates, val_dates = chronological_split(panel, available, config.validation_weeks)
            if len(train_dates) < minimum_train_weeks:
                raise ValueError("Insufficient historical training dates")
            masks_ = {k: common[d] & np.isfinite(panel.y[d]) for k, d in
                      (("train", train_dates), ("val", val_dates), ("all", available))}
            dates_ = {"train": train_dates, "val": val_dates, "all": available}
            ys = {k: panel.y[dates_[k]][masks_[k]] for k in dates_}
            gs = {k: _groups(dates_[k], masks_[k]) for k in dates_}
            if len(ys["train"]) < 1000 or len(ys["val"]) < 100:
                raise ValueError("Insufficient training or validation rows")
            xs = {k: panel.x[dates_[k]][masks_[k]] for k in dates_}
            classical, info = fit_classical(xs["train"], ys["train"], gs["train"],
                                            xs["val"], ys["val"], gs["val"], config,
                                            x_all=xs["all"], y_all=ys["all"], g_all=gs["all"])
            logs.append({"refit_date": str(signal.date()), "model": "ml_ensemble", **info})
            final_dates = available if config.refit_on_validation else train_dates
            residual = panel.residual[final_dates].copy()
            residual[~(common[final_dates] & np.isfinite(panel.y[final_dates]))] = np.nan
            scale = float(np.nanmedian(np.nanstd(residual, axis=1)))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid historical expected-return calibration")
            audits.append({"refit_date": str(signal.date()),
                           "train_first_signal": str(panel.dates[train_dates[0]].date()),
                           "train_last_signal": str(panel.dates[train_dates[-1]].date()),
                           "train_latest_label_exit": str(panel.exit_dates[train_dates].max().date()),
                           "validation_first_signal": str(panel.dates[val_dates[0]].date()),
                           "validation_last_signal": str(panel.dates[val_dates[-1]].date()),
                           "validation_latest_label_exit": str(panel.exit_dates[val_dates].max().date()),
                           "final_fit_first_signal": str(panel.dates[final_dates[0]].date()),
                           "final_fit_last_signal": str(panel.dates[final_dates[-1]].date()),
                           "final_fit_latest_label_exit": str(panel.exit_dates[final_dates].max().date()),
                           "train_samples": len(ys["train"]), "validation_samples": len(ys["val"]),
                           "final_fit_samples": len(ys["all"] if config.refit_on_validation else ys["train"]),
                           "weekly_residual_scale": scale})
            fitted = {}
            print(f"Refit {signal.date()}: {len(ys['train'])} train / {len(ys['val'])} validation / "
                  f"{len(ys['all'])} final rows", flush=True)
            for name, length, seed, kind in configs:
                array = panel.x[:, :, None, :] if kind == "mlp" else sequences[length]
                arrays = {k: array[dates_[k]][masks_[k]] for k in dates_}
                model, info = fit_neural(arrays["train"], ys["train"], gs["train"],
                                         arrays["val"], ys["val"], gs["val"], config, kind, seed,
                                         x_all=arrays["all"], y_all=ys["all"], g_all=gs["all"])
                fitted[name] = model
                for row in info.pop("history"):
                    curves.append({"refit_date": str(signal.date()), "model": name, **row})
                logs.append({"refit_date": str(signal.date()), "model": name, **info})
                torch.save(model.state_dict(), checkpoints / f"{name}.pt")
                print(f"  {name}: epoch {info['best_epoch']}, val IC {info['validation_ic']:+.4f}, "
                      f"{info['seconds']:.1f}s", flush=True)
            # Save partial progress even if a later refit fails.
            pd.DataFrame(logs).to_csv(output / "training_log.csv", index=False)
            pd.DataFrame(audits).to_csv(output / "timing_audit.csv", index=False)
        scales[step] = scale
        eligible = common[t]
        for name, values in classical_predict(classical, panel.x[t, eligible]).items():
            predictions[name][step, eligible] = values
        for name, length, seed, kind in configs:
            array = panel.x[t, eligible, None, :] if kind == "mlp" else sequences[length][t, eligible]
            predictions[name][step, eligible] = neural_predict(fitted[name], array)
    names = model_names(config)
    for ens, members in ((names["mlp"], names["mlp_members"]), (names["primary"], names["gru_members"])):
        predictions[ens] = np.stack([score_ensemble([predictions[m][s] for m in members])
                                     for s in range(len(test_ids))])
    predictions[names["blend"]] = np.stack([
        score_ensemble([predictions[names["primary"]][s], predictions["ml_ensemble"][s]])
        for s in range(len(test_ids))])
    return predictions, scales, common, logs, curves, audits


def backtest(panel, test_ids, predictions, scales, config, strategies, alpha_ic=_UNSET,
             benchmarks=True, record_weights=False, risk_model=None, weight_rule=None):
    """Same covariance, constraints, execution dates and costs for every strategy.

    ``risk_model`` is an optional callable ``(step, t, active, past_returns) -> annualized
    covariance`` (see ``equity.risk``); the default is the Ledoit-Wolf estimate on the
    trailing 52 weeks. Each row also records the optimizer's predicted annual volatility.
    Optional weight_rule(scores, sectors, config) replaces only learned-signal allocation;
    the benchmark books and all execution/cost accounting remain unchanged.
    """
    names = list(strategies) + (BENCHMARKS if benchmarks else [])
    previous = {name: np.zeros(len(panel.tickers)) for name in names}
    sectors_all = np.asarray(panel.sectors)
    rows, weight_rows, profiles, risk = [], [], [], []
    for step, t in enumerate(test_ids):
        # Every eligibility decision uses signal-time information only.
        past = panel.weekly_returns.iloc[max(0, t-51):t+1]
        eligible = np.isfinite(predictions["ml_ensemble"][step]) & np.isfinite(past.to_numpy()).all(axis=0)
        active = np.flatnonzero(eligible)
        past_active = past.iloc[:, active].to_numpy()
        covariance = (covariance_annual(past_active) if risk_model is None
                      else risk_model(step, t, active, past_active))
        sectors = sectors_all[active].tolist()
        eig = np.linalg.eigvalsh(covariance)
        risk.append({"signal_date": str(panel.dates[t].date()), "eligible": len(active),
                     "min_cov_eigenvalue": eig.min(),
                     "condition_number": eig.max() / max(eig.min(), 1e-300)})
        terminal = step == len(test_ids) - 1
        for name in names:
            if name == "equal_weight":
                w_active = equal_weight(sectors, config)
            elif name == "min_variance":
                w_active = optimize(np.zeros(len(active)), covariance, sectors, scales[step], config)
            elif weight_rule is not None:
                w_active = weight_rule(predictions[name][step, active], sectors, config)
            else:
                w_active = optimize(predictions[name][step, active], covariance, sectors,
                                    scales[step], config, alpha_ic=alpha_ic)
            w = np.zeros(len(panel.tickers)); w[active] = w_active
            net, gross, turnover, cost, drifted, exit_turnover = portfolio_step(
                previous[name], w, panel.holding_returns[t], panel.rf[t], config.cost_bps, terminal)
            previous[name] = drifted
            rows.append({"strategy": name, "signal_date": panel.dates[t],
                         "entry_date": panel.entry_dates[t], "exit_date": panel.exit_dates[t],
                         "return": net, "gross_return": gross, "rf": panel.rf[t],
                         "turnover": turnover, "exit_turnover": exit_turnover,
                         # The initial build is not rebalancing; terminal sale is excluded.
                         "rebalance_turnover": np.nan if step == 0 else turnover - exit_turnover,
                         "cost_fraction": cost,
                         "pred_vol": float(np.sqrt(max(w_active @ covariance @ w_active, 0.0)))})
            profiles.append({"strategy": name, "signal_date": panel.dates[t],
                             **weight_profile(w_active, config.max_weight)})
            if record_weights:
                weight_rows += [{"strategy": name, "signal_date": panel.dates[t],
                                 "ticker": panel.tickers[j], "weight": w[j]} for j in active]
        if benchmarks:
            rows.append({"strategy": "market_benchmark", "signal_date": panel.dates[t],
                         "entry_date": panel.entry_dates[t], "exit_date": panel.exit_dates[t],
                         "return": panel.market[t], "gross_return": panel.market[t], "rf": panel.rf[t],
                         "turnover": 0.0, "exit_turnover": 0.0, "rebalance_turnover": 0.0,
                         "cost_fraction": 0.0})
    return pd.DataFrame(rows), pd.DataFrame(weight_rows), pd.DataFrame(profiles), pd.DataFrame(risk)


def overlap_with(weights, reference="min_variance"):
    """Mean weekly holdings overlap sum_i min(w_i, w_ref_i) with a reference portfolio
    (1 = identical, 0 = disjoint). Shows whether the risk model or the signal picks names."""
    ref = weights[weights.strategy == reference][["signal_date", "ticker", "weight"]]
    merged = weights.merge(ref, on=["signal_date", "ticker"], suffixes=("", "_ref"))
    merged["common"] = np.minimum(merged.weight, merged.weight_ref)
    return merged.groupby(["strategy", "signal_date"]).common.sum().groupby("strategy").mean()


def summarize(bt, profiles=None, overlap=None):
    out = []
    for name, g in bt.groupby("strategy", sort=False):
        row = {"strategy": name, **performance(g["return"], g.rf, g.rebalance_turnover)}
        if profiles is not None and name in set(profiles.strategy):
            p = profiles[profiles.strategy == name]
            row.update({"Names Held": p.names_held.mean(), "Effective N": p.effective_n.mean(),
                        "Interior Weights": p.interior.mean()})
        if overlap is not None and name in overlap.index:
            row["MinVar Overlap"] = overlap.loc[name]
        out.append(row)
    return pd.DataFrame(out).set_index("strategy")


def cost_scenarios(g, bps_list=(0, 10, 25, 50)):
    """Reprice fixed target weights at other cost levels (weights do not depend on costs)."""
    out = []
    regular = (g.turnover - g.exit_turnover).to_numpy()
    for bps in bps_list:
        r = (1 - regular * bps / 10000) * (1 + g.gross_return.to_numpy()) - 1
        r = (1 + r) * (1 - g.exit_turnover.to_numpy() * bps / 10000) - 1
        out.append({"cost_bps": bps, **performance(r, g.rf, g.rebalance_turnover)})
    return out


def significance_family(bt, candidates, baseline, config, family):
    base = bt[bt.strategy == baseline].reset_index(drop=True)
    rows = []
    for name in candidates:
        c = bt[bt.strategy == name].reset_index(drop=True)
        rows.append({"family": family, "strategy": name, "baseline": baseline, **paired_bootstrap(
            c["return"], base["return"], base.rf, samples=config.bootstrap_samples,
            block=config.bootstrap_block_weeks)})
    frame = pd.DataFrame(rows)
    frame["holm_p_value"] = holm_adjust(frame.mean_p_value)
    return frame


def load_v1_predictions(path, panel, test_ids):
    """Saved v1 scores (main branch run) aligned to this run's dates/tickers."""
    v1 = pd.read_csv(path, parse_dates=["signal_date"])
    v1 = v1[v1.model.isin(["ml_ensemble", "mlp", "gru_12w_seed42"])]
    dates = panel.dates[test_ids]
    out = {}
    for model, g in v1.groupby("model"):
        wide = g.pivot(index="signal_date", columns="ticker", values="prediction")
        out[model] = wide.reindex(index=dates, columns=panel.tickers).to_numpy()
    return out


def run(root: Path, config=Config(), smoke=False, output_name=None, save_detail=True):
    started = time.perf_counter()
    if smoke:
        config = replace(config, test_end="2018-11-23", max_epochs=2,
                         sequence_lengths=(4, 12), seeds=(42,), bootstrap_samples=99,
                         alpha_ic_sensitivity=(config.alpha_ic, None))
    output = root / (output_name or ("results_smoke" if smoke else "results"))
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    print("Loading and auditing course data...", flush=True)
    panel = load_panel(root / "data", config)
    test_ids = np.flatnonzero((panel.dates >= config.test_start) &
                              (panel.dates <= config.test_end) & ~panel.exit_dates.isna())
    if not len(test_ids):
        raise ValueError("No evaluable test dates")
    predictions, scales, common, logs, curves, audits = train_and_predict(
        panel, config, test_ids, output, checkpoints)
    pd.DataFrame(curves).to_csv(output / "learning_curves.csv", index=False)
    names = model_names(config)
    primary = names["primary"]
    singles = names["mlp_members"][:1] + [f"gru_{k}w_seed42" for k in config.sequence_lengths]
    singles += [m for m in names["gru_members"] if m not in singles]
    traded = ["ml_ensemble", names["mlp"], primary, names["blend"]] + singles
    print("Training complete. Running portfolios and statistical comparisons...", flush=True)
    bt, weights, profiles, risk = backtest(panel, test_ids, predictions, scales, config,
                                           traded, record_weights=True)
    metric_df = summarize(bt, profiles, overlap_with(weights))
    bt.to_csv(output / "backtest.csv", index=False)
    metric_df.to_csv(output / "performance.csv")
    risk.to_csv(output / "risk_audit.csv", index=False)
    panel.universe.to_csv(output / "universe.csv")
    if save_detail:
        weights.to_csv(output / "weights.csv.gz", index=False)
    # Prediction quality on the same eligible rows every model is traded on.
    pred_rows, signal_stats = [], []
    for name, values in predictions.items():
        rows = np.isfinite(values)
        step_ids, stock_ids = np.nonzero(rows)
        t_ids = test_ids[step_ids]
        frame = pd.DataFrame({"model": name, "signal_date": panel.dates[t_ids],
                              "ticker": np.asarray(panel.tickers)[stock_ids],
                              "prediction": values[rows], "target": panel.y[t_ids, stock_ids],
                              "realized_residual": panel.residual[t_ids, stock_ids]})
        pred_rows.append(frame)
        ics = rank_ic_by_date(frame.prediction, frame.target, frame.signal_date)
        signal_stats.append({"model": name, **ic_summary(ics)})
    if save_detail:
        pd.concat(pred_rows).to_csv(output / "predictions.csv.gz", index=False)
    signal_df = pd.DataFrame(signal_stats)
    signal_df.to_csv(output / "signal_metrics.csv", index=False)
    sig = pd.concat([
        significance_family(bt, [names["mlp"], primary, names["blend"]], "ml_ensemble", config,
                            "A: model vs ML baseline"),
        significance_family(bt, ["ml_ensemble", names["mlp"], primary], "min_variance", config,
                            "B: signal vs zero-alpha portfolio")])
    sig.to_csv(output / "significance.csv", index=False)
    focus = ["ml_ensemble", names["mlp"], primary, names["blend"]] + BENCHMARKS
    sensitivity = []
    for name in focus:
        sensitivity += [{"strategy": name, **row} for row in cost_scenarios(bt[bt.strategy == name])]
    pd.DataFrame(sensitivity).to_csv(output / "cost_sensitivity.csv", index=False)
    subperiods = []
    for name in focus + ["market_benchmark"]:
        g = bt[bt.strategy == name]
        for label, mask in [("pre_2020", g.signal_date < "2020-01-01"),
                            ("2020", g.signal_date >= "2020-01-01")]:
            h = g[mask]
            if len(h) > 2:
                subperiods.append({"strategy": name, "period": label,
                                   **performance(h["return"], h.rf, h.rebalance_turnover)})
    pd.DataFrame(subperiods).to_csv(output / "subperiods.csv", index=False)
    # Alpha-scaling sensitivity: identical v2 signals, only the IC factor changes.
    alpha_rows = []
    signal_set = ["ml_ensemble", names["mlp"], primary]
    for ic in config.alpha_ic_sensitivity:
        print(f"Alpha-scaling sensitivity: IC={ic}", flush=True)
        if ic == config.alpha_ic:
            sbt, sprof = bt[bt.strategy.isin(signal_set)], profiles[profiles.strategy.isin(signal_set)]
            sw = weights[weights.strategy.isin(signal_set)]
        else:
            sbt, sw, sprof, _ = backtest(panel, test_ids, predictions, scales, config, signal_set,
                                         alpha_ic=ic, benchmarks=False, record_weights=True)
        mv_weights = weights[weights.strategy == "min_variance"]
        perf = summarize(sbt, sprof, overlap_with(pd.concat([sw, mv_weights])))
        for name in signal_set:
            alpha_rows.append({"alpha_ic": "none (v1)" if ic is None else ic, "strategy": name,
                               **perf.loc[name].to_dict()})
    pd.DataFrame(alpha_rows).to_csv(output / "alpha_scaling_sensitivity.csv", index=False)
    # 2x2 attribution: {v1, v2 signals} x {v1 uncalibrated, v2 IC-scaled portfolio}.
    v1_path = root / "results" / "v1_original_spec" / "predictions.csv.gz"
    if v1_path.exists() and config.universe_metric == "share_volume" and not smoke:
        print("Attribution: re-trading saved v1 signals...", flush=True)
        v1 = load_v1_predictions(v1_path, panel, test_ids)
        attribution = []
        pairs = [("ml_ensemble", "ml_ensemble"), ("mlp", names["mlp"]),
                 ("gru_12w_seed42", primary)]
        for portfolio_label, ic in (("v1 uncalibrated alpha", None), ("v2 IC-scaled alpha", config.alpha_ic)):
            vbt, vw, vprof, _ = backtest(panel, test_ids, v1, scales, config, list(v1),
                                         alpha_ic=ic, benchmarks=False, record_weights=True)
            vperf = summarize(vbt, vprof, overlap_with(
                pd.concat([vw, weights[weights.strategy == "min_variance"]])))
            v2perf = pd.DataFrame([r for r in alpha_rows if r["alpha_ic"] ==
                                   ("none (v1)" if ic is None else ic)]).set_index("strategy")
            for v1_name, v2_name in pairs:
                attribution.append({"signals": "v1", "portfolio": portfolio_label, "model": v2_name,
                                    **vperf.loc[v1_name].to_dict()})
                attribution.append({"signals": "v2", "portfolio": portfolio_label, "model": v2_name,
                                    **v2perf.loc[v2_name].drop("alpha_ic").to_dict()})
        pd.DataFrame(attribution).to_csv(output / "attribution.csv", index=False)
    diagnostics = {**panel.diagnostics, "elapsed_seconds": time.perf_counter()-started,
                   "test_first_signal": str(panel.dates[test_ids[0]].date()),
                   "test_last_signal": str(panel.dates[test_ids[-1]].date()),
                   "first_execution": str(panel.entry_dates[test_ids[0]].date()),
                   "last_exit": str(panel.exit_dates[test_ids[-1]].date()),
                   "test_weeks": len(test_ids), "refits": len(audits),
                   "primary_model": primary, "smoke_test": smoke, "spec_version": "v2",
                   "python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__}
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print(metric_df.round(4).to_string(), flush=True)
    print(f"Completed in {diagnostics['elapsed_seconds']:.1f}s; results: {output}", flush=True)
    return output
