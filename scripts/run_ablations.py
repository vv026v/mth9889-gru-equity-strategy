"""Ablations of the 12-week GRU alpha model (feature groups, loss, refit, permuted labels)
plus a random-score null, all traded with the v2 optimizer. Output: results_ablation_risk/ablation/."""
from dataclasses import replace
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.ablation import (FEATURE_GROUPS, common_mask, ensemble, group_columns, ic_series, keep_columns,
                             random_scores, residual_scales, sequence_array, train_variant)
from equity.config import Config
from equity.data import load_panel
from equity.experiment import backtest, significance_family, summarize
from equity.signals import ic_summary

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=3, help="seeds per variant (42, 7, 2026, 11, 99)")
parser.add_argument("--random-draws", type=int, default=20)
parser.add_argument("--output", default="results_ablation_risk/ablation")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

config = Config()
seeds = (42, 7, 2026, 11, 99)[:args.seeds]
if args.smoke:
    config = replace(config, test_end="2018-11-23", max_epochs=2, bootstrap_samples=99)
    seeds, args.random_draws = seeds[:1], 2
out = ROOT / (args.output + ("_smoke" if args.smoke else ""))
out.mkdir(parents=True, exist_ok=True)

started = time.perf_counter()
panel = load_panel(ROOT / "data", config)
test_ids = np.flatnonzero((panel.dates >= config.test_start) & (panel.dates <= config.test_end)
                          & ~panel.exit_dates.isna())
length = config.primary_sequence
common = common_mask(panel, max(config.sequence_lengths))     # same rows as the main experiment
scales = residual_scales(panel, config, test_ids, common)
all_cols = list(range(len(panel.feature_names)))
print(f"{len(test_ids)} test weeks, {len(seeds)} seeds, feature groups: "
      f"{ {g: len(c) for g, c in group_columns(panel.feature_names).items()} }", flush=True)

variants = [("full", dict())]
variants += [(f"drop_{g}", dict(drop=(g,))) for g in FEATURE_GROUPS]
variants += [("mse_loss", dict(loss="mse")), ("no_refit", dict(refit=False)),
             ("permuted_labels", dict(permute=True))]

predictions, per_seed, log = {}, {}, []
full_windows = sequence_array(panel, length, all_cols)
for name, spec in variants:
    cols = keep_columns(panel.feature_names, spec.get("drop", ()))
    windows = full_windows if len(cols) == len(all_cols) else full_windows[..., cols]
    t0 = time.perf_counter()
    preds = train_variant(panel, config, test_ids, windows, common, seeds,
                          loss=spec.get("loss", "ic"), refit=spec.get("refit", True),
                          permute=spec.get("permute", False), log=log, label=name)
    per_seed[name] = preds
    predictions[name] = ensemble(preds)
    print(f"  {name:18s} {len(cols):2d} features  {time.perf_counter() - t0:6.1f}s", flush=True)
    del windows

# Signal quality: per-seed and ensemble rank IC against the realized residual label.
ic_rows, ic_ens = [], {}
for name, preds in per_seed.items():
    seed_means = []
    for seed, scores in preds.items():
        s = ic_series(panel, test_ids, scores)
        seed_means.append(s.mean())
    ens = ic_series(panel, test_ids, predictions[name])
    ic_ens[name] = ens
    summary = ic_summary(ens)
    ic_rows.append({"variant": name, "features": len(keep_columns(
        panel.feature_names, dict(variants)[name].get("drop", ()))),
        "seed_mean_ic": np.mean(seed_means), "seed_ic_std": np.std(seed_means, ddof=1)
        if len(seed_means) > 1 else np.nan, **{f"ensemble_{k}": v for k, v in summary.items()}})
ic_df = pd.DataFrame(ic_rows).set_index("variant")
# Paired difference of weekly ensemble IC vs the full model (more powerful than Sharpe).
for name in ic_df.index:
    d = (ic_ens[name] - ic_ens["full"]).dropna()
    ic_df.loc[name, "ic_diff_vs_full"] = d.mean() if name != "full" else 0.0
    ic_df.loc[name, "ic_diff_t"] = (d.mean() / d.std(ddof=1) * np.sqrt(len(d))
                                    if name != "full" and d.std(ddof=1) > 0 else np.nan)
ic_df.to_csv(out / "signal_ablation.csv")
pd.DataFrame(ic_ens).to_csv(out / "weekly_ic.csv")

# Portfolio evidence: identical optimizer, caps and costs for every variant and random draw.
nulls = random_scores(test_ids, len(panel.tickers), common, args.random_draws)
traded_preds = {"ml_ensemble": np.where(common[test_ids], 0.0, np.nan), **predictions, **nulls}
strategies = [v for v, _ in variants] + list(nulls)
print("Backtesting variants and random-score null...", flush=True)
bt, _, profiles, _ = backtest(panel, test_ids, traded_preds, scales, config, strategies)
perf = summarize(bt, profiles)
perf.to_csv(out / "performance.csv")
bt.to_csv(out / "backtest.csv.gz", index=False)

variant_names = [v for v, _ in variants]
sig = significance_family(bt, [v for v in variant_names if v != "full"], "full", config,
                          "Ablation vs full GRU")
sig.to_csv(out / "significance_vs_full.csv", index=False)

null_sharpe = perf.loc[list(nulls), "Sharpe"]
null_summary = {"draws": len(null_sharpe), "mean_sharpe": null_sharpe.mean(),
                "sd_sharpe": null_sharpe.std(ddof=1), "min_sharpe": null_sharpe.min(),
                "max_sharpe": null_sharpe.max(),
                "full_sharpe": perf.loc["full", "Sharpe"],
                "share_of_random_draws_above_full": float((null_sharpe >= perf.loc["full", "Sharpe"]).mean()),
                "random_mean_cagr": perf.loc[list(nulls), "CAGR"].mean(),
                "random_cagr_sd": perf.loc[list(nulls), "CAGR"].std(ddof=1)}
pd.Series(null_summary).to_csv(out / "random_null_summary.csv", header=["value"])
pd.DataFrame(log).to_csv(out / "training_log.csv", index=False)
np.savez_compressed(out / "predictions.npz", **{k: v for k, v in predictions.items()},
                    test_dates=panel.dates[test_ids].astype(str).to_numpy())

pd.set_option("display.width", 220)
print(ic_df[["features", "seed_mean_ic", "seed_ic_std", "ensemble_mean_rank_ic", "ensemble_ic_t_stat",
             "ic_diff_vs_full", "ic_diff_t"]].round(4).to_string())
print(perf.loc[variant_names, ["CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]].round(3).to_string())
print(pd.Series(null_summary).round(3).to_string())
print(f"Completed in {time.perf_counter() - started:.0f}s; results: {out}", flush=True)
