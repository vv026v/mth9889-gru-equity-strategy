"""Exponential training-date weighting, isolated from the saved main results."""
from pathlib import Path
from dataclasses import replace
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.config import Config
from equity.data import load_panel, make_sequences, training_dates
from equity.models import time_decay_weights
from equity.ablation import residual_scales
from equity.experiment import train_and_predict, backtest, summarize, chronological_split
from equity.metrics import paired_bootstrap, block_indices, holm_adjust
from equity.signals import rank_ic_by_date
from run_sensitivity_study import (PRIMARY, LABELS, environment, test_indices,
                                   save_predictions, history_audit, split_metrics, format_perf)


def ic_difference(a, b, cfg):
    diff = np.asarray(a) - np.asarray(b)
    if not np.isfinite(diff).all():
        raise ValueError("IC comparison requires defined IC on every paired date")
    rng = np.random.default_rng(42)
    centered = diff - diff.mean()
    values, null = [], []
    for _ in range(cfg.bootstrap_samples):
        ids = block_indices(len(diff), cfg.bootstrap_block_weeks, rng)
        values.append(diff[ids].mean()); null.append(centered[ids].mean())
    return dict(mean_ic_difference=diff.mean(), ic_ci_low=np.quantile(values, .025),
                ic_ci_high=np.quantile(values, .975),
                ic_p_value=(1 + np.sum(np.abs(null) >= abs(diff.mean()))) / (cfg.bootstrap_samples + 1))


def weight_audit(panel, ids, cfg):
    rows = []
    for step, t in enumerate(ids):
        if step % cfg.refit_weeks:
            continue
        available = training_dates(panel, t, cfg)
        train, _ = chronological_split(panel, available, cfg.validation_weeks)
        for stage, dates in [("selection_train", train), ("final_refit", available)]:
            # Check weekly indices represent actual elapsed weeks, not compressed dates.
            elapsed = (panel.dates[dates[-1]] - panel.dates[dates]).days.to_numpy() / 7
            np.testing.assert_allclose(elapsed, dates[-1] - dates)
            w = time_decay_weights(dates, cfg.time_half_life_weeks)
            rows.append(dict(refit_date=panel.dates[t], stage=stage, weeks=len(dates),
                             oldest_to_newest_weight=w[0]/w[-1],
                             effective_weeks=w.sum()**2 / np.square(w).sum(),
                             recent_26w_weight_share=w[elapsed < 26].sum()/w.sum()))
    return pd.DataFrame(rows)


def run(cfg, out):
    panel = load_panel(ROOT / "data", cfg)
    ids = test_indices(panel, cfg)
    _, common = make_sequences(panel, 26)
    scales = residual_scales(panel, replace(cfg, train_weeks=156), ids, common)
    bts, perfs, signals, subperiods, audits, ic_by_variant = {}, [], [], [], [], {}
    for weeks in (52, 156):
        for half in (None, 26, 13):
            name = f"history_{weeks}w_" + ("uniform" if half is None else f"half_{half}w")
            c = replace(cfg, train_weeks=weeks, time_half_life_weeks=half)
            dest = out / name; dest.mkdir(parents=True, exist_ok=True)
            (dest / "config.json").write_text(json.dumps(c.to_dict(), indent=2))
            history_audit(panel, ids, c).to_csv(dest / "history_audit.csv", index=False)
            wa = weight_audit(panel, ids, c); wa["variant"] = name; audits.append(wa)
            wa.to_csv(dest / "weight_audit.csv", index=False)
            print(f"\nVARIANT {name}: {len(ids)} test weeks", flush=True)
            fit_configs = [(f"mlp_seed{s}", 1, s, "mlp") for s in c.seeds]
            fit_configs += [(f"gru_12w_seed{s}", 12, s, "gru") for s in c.seeds]
            checkpoints = ROOT / "checkpoints" / "ema_study" / name
            checkpoints.mkdir(parents=True, exist_ok=True)
            preds, _, _, logs, curves, timing = train_and_predict(
                panel, c, ids, dest, checkpoints, minimum_train_weeks=20, fit_configs=fit_configs)
            pd.DataFrame(curves).to_csv(dest / "learning_curves.csv", index=False)
            traded = PRIMARY + ["gru_ml_blend"] + [f"gru_12w_seed{s}" for s in c.seeds]
            bt, weights, profiles, risk = backtest(panel, ids, preds, scales, c, traded, record_weights=True)
            perf = summarize(bt, profiles).reset_index()
            bt.to_csv(dest / "backtest.csv.gz", index=False)
            perf.to_csv(dest / "performance.csv", index=False)
            weights.to_csv(dest / "weights.csv.gz", index=False)
            risk.to_csv(dest / "risk_audit.csv", index=False)
            save_predictions(preds, panel, ids, dest)
            ic_by_variant[name] = {model: rank_ic_by_date(
                preds[model].ravel(), panel.y[ids].ravel(),
                np.repeat(panel.dates[ids], len(panel.tickers))) for model in PRIMARY}
            sig = pd.read_csv(dest / "signal_metrics.csv")
            sub = split_metrics(bt)
            for tab in (perf, sig, sub):
                tab["variant"] = name; tab["history_weeks"] = weeks
                tab["weighting"] = "uniform" if half is None else f"half_{half}w"
            perfs.append(perf); signals.append(sig); subperiods.append(sub); bts[name] = bt
            (dest / "complete.json").write_text(json.dumps({"variant": name, "test_weeks": len(ids)}))

    perf = pd.concat(perfs); signal = pd.concat(signals); subs = pd.concat(subperiods)
    perf.to_csv(out / "performance.csv", index=False)
    signal.to_csv(out / "signal_metrics.csv", index=False)
    subs.to_csv(out / "subperiods.csv", index=False)
    pd.concat(audits).to_csv(out / "weight_audit.csv", index=False)
    rows, bench, control = [], [], []
    def series(bt, model):
        return bt[bt.strategy == model].sort_values("signal_date").set_index("signal_date")
    for name, bt in bts.items():
        for benchmark in ["equal_weight", "min_variance", "market_benchmark"]:
            np.testing.assert_allclose(series(bt, benchmark)["return"],
                                       series(next(iter(bts.values())), benchmark)["return"], atol=1e-12, rtol=0)
        weeks = int(name.split("_")[1][:-1]); baseline = f"history_{weeks}w_uniform"
        for model in PRIMARY:
            a = series(bt, model); b = series(bts[baseline], model)
            assert a.index.equals(b.index)
            if name != baseline:
                row = dict(variant=name, baseline=baseline, model=model,
                           family="Primary GRU" if model == "gru_12w_ens" else "Secondary ML/MLP")
                row.update(paired_bootstrap(a["return"], b["return"], a.rf,
                                            cfg.bootstrap_samples, cfg.bootstrap_block_weeks))
                row.update(ic_difference(ic_by_variant[name][model], ic_by_variant[baseline][model], cfg))
                rows.append(row)
            ew = series(bt, "equal_weight")
            row = dict(variant=name, model=model, baseline="equal_weight")
            row.update(paired_bootstrap(a["return"], ew["return"], a.rf,
                                        cfg.bootstrap_samples, cfg.bootstrap_block_weeks)); bench.append(row)
        if name == baseline and len(ids) == 107:
            old = pd.read_csv(ROOT / "results_training_windows" / f"history_{weeks}w" / "backtest.csv.gz", parse_dates=["signal_date"])
            for model in PRIMARY:
                a, b = series(bt, model), series(old, model)
                assert a.index.equals(b.index)
                delta = float(np.max(abs(a["return"] - b["return"])))
                control.append(dict(variant=name, model=model, max_abs_return_difference=delta))
                np.testing.assert_allclose(a["return"], b["return"], atol=1e-9, rtol=0)
    comparisons = pd.DataFrame(rows)
    for fam, ix in comparisons.groupby("family").groups.items():
        comparisons.loc[ix, "mean_holm_p"] = holm_adjust(comparisons.loc[ix, "mean_p_value"])
        comparisons.loc[ix, "ic_holm_p"] = holm_adjust(comparisons.loc[ix, "ic_p_value"])
    comparisons.to_csv(out / "comparisons_vs_uniform.csv", index=False)
    benchmarks = pd.DataFrame(bench); benchmarks["mean_holm_p"] = holm_adjust(benchmarks.mean_p_value)
    benchmarks.to_csv(out / "comparisons_vs_equal_weight.csv", index=False)
    pd.DataFrame(control).to_csv(out / "uniform_reproduction.csv", index=False)
    table = perf[perf.strategy.isin(PRIMARY)].merge(signal[["variant", "model", "mean_rank_ic", "positive_ic_fraction"]],
                                                  left_on=["variant", "strategy"], right_on=["variant", "model"])
    table.to_csv(out / "combined_metrics.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    primary = table[table.strategy == "gru_12w_ens"]
    labels = [f"{r.history_weeks // 52}y / {r.weighting}" for r in primary.itertuples()]
    axs[0].bar(labels, primary.mean_rank_ic); axs[0].set_ylabel("Mean Rank IC")
    axs[1].bar(labels, primary.Sharpe); axs[1].set_ylabel("Net Sharpe")
    axs[1].axhline(perf[perf.strategy == "equal_weight"].Sharpe.iloc[0], color="black", ls="--", label="Equal weight")
    axs[1].legend()
    for ax in axs:
        ax.tick_params(axis="x", rotation=40); ax.grid(axis="y", alpha=.2)
    fig.suptitle("GRU: history length and exponential training weights")
    fig.tight_layout(); fig.savefig(out / "ema_comparison.png", dpi=180); plt.close(fig)
    columns = ["history_weeks", "weighting", "strategy", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]
    report = "# Time-exponential weighting of training samples\n\n"
    report += "Only training samples are exponentially weighted by date; validation and test scoring stay equally weighted. The prediction signal is not EMA-smoothed, and the stock holdings still use the original optimizer.\n\n"
    report += "Fixed 1/3-year windows x uniform / 26-week half-life / 13-week half-life; 3 neural-network seeds per setting, 107 test weeks (full run).\n"
    report += "For the other settings and limitations see the [experiment design](../docs/EMA_STUDY_PLAN.md).\n\n## IC and trading results\n\n"
    report += format_perf(table[columns]) + "\n\n## Weighted vs uniform with the same window\n\n"
    report += comparisons[["variant", "model", "mean_ic_difference", "ic_ci_low", "ic_ci_high", "ic_holm_p",
                            "annual_mean_difference", "mean_ci_low", "mean_ci_high", "mean_holm_p"]].to_markdown(index=False, floatfmt=".4f")
    report += "\n\nThe mean return difference is the weekly mean difference x 52, not a CAGR difference. The mean and the IC each get a within-family Holm correction; 4 comparisons for the GRU and 8 in total for ML/MLP."
    report += "Sharpe differences and intervals are in comparisons_vs_uniform.csv; comparisons against stock equal weight are in comparisons_vs_equal_weight.csv.\n\n"
    report += "## Before and after 2020\n\n" + format_perf(subs[subs.strategy == "gru_12w_ens"][["variant", "period", "CAGR", "Sharpe", "Weeks"]])
    report += "\n\n## Limits of interpretation\n\nIC and portfolio return may disagree; weighting may adapt to the recent period, but it may also shrink the effective sample and amplify noise."
    report += "The half-lives were not tuned on test performance; all results come from the same already-seen test period and cannot be treated as new out-of-sample confirmation."
    report += "Neural networks weight by training date, while traditional ML weights by stock-date sample; when the number of valid stocks changes, the units differ slightly.\n\n"
    report += "![GRU comparison](ema_comparison.png)\n"
    (out / "REPORT.md").write_text(report)
    (out / "validation_summary.json").write_text(json.dumps(dict(test_weeks=len(ids), variants=len(bts),
        benchmark_paths_identical=True, uniform_controls_reproduced=control, timing_audited=True), indent=2))
    print(table[columns].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(); cfg = Config(); start = time.perf_counter()
    if args.smoke:
        cfg = replace(cfg, test_end="2018-11-23", max_epochs=2, seeds=(42,), bootstrap_samples=99)
    out = ROOT / ("results_ema_training_smoke" if args.smoke else "results_ema_training")
    out.mkdir(exist_ok=True)
    (out / "environment.json").write_text(json.dumps(environment(cfg), indent=2))
    run(cfg, out)
    print(f"Completed in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
