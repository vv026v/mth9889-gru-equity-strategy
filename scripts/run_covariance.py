"""Risk-model comparison: sample, Ledoit-Wolf, PCA factor and conditional-autoencoder factor
covariances inside the same optimizer, crossed with the saved v2 alpha signals.
Output: results_ablation_risk/covariance/."""
from dataclasses import replace
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.config import Config
from equity.data import load_panel
from equity.experiment import backtest, significance_family, summarize
from equity.risk import (AuditedRisk, ConditionalAutoencoderRisk, LedoitWolfRisk, PCAFactorRisk,
                         SampleRisk)

parser = argparse.ArgumentParser()
parser.add_argument("--signals", default="results", help="folder with predictions.csv.gz and timing_audit.csv")
parser.add_argument("--output", default="results_ablation_risk/covariance")
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--k-check", type=int, default=None,
                    help="sensitivity run: Ledoit-Wolf plus PCA and both autoencoders at this K only")
parser.add_argument("--max-weight", type=float, default=None,
                    help="sensitivity run: per-stock cap (default 0.02, the course baseline value)")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()

config = Config() if args.max_weight is None else replace(Config(), max_weight=args.max_weight)
if args.smoke:
    config = replace(config, test_end="2018-11-23", bootstrap_samples=99)
if args.max_weight and args.output == "results_ablation_risk/covariance":
    args.output = f"results_ablation_risk/covariance_cap{round(args.max_weight * 100)}"
if args.k_check and args.output == "results_ablation_risk/covariance":
    args.output = f"results_ablation_risk/covariance_k{args.k_check}"
out = ROOT / (args.output + ("_smoke" if args.smoke else ""))
out.mkdir(parents=True, exist_ok=True)
seeds = (42, 7, 2026, 11, 99)[:args.seeds] if not args.smoke else (42,)

started = time.perf_counter()
panel = load_panel(ROOT / "data", config)
test_ids = np.flatnonzero((panel.dates >= config.test_start) & (panel.dates <= config.test_end)
                          & ~panel.exit_dates.isna())

# Saved alpha scores (v2 run), aligned to this run's dates and tickers.
signal_dir = ROOT / args.signals
saved = pd.read_csv(signal_dir / "predictions.csv.gz", parse_dates=["signal_date"])
models = ["ml_ensemble", "mlp_ens", "gru_12w_ens"]
dates = panel.dates[test_ids]
predictions = {}
for model in models:
    wide = saved[saved.model == model].pivot(index="signal_date", columns="ticker", values="prediction")
    predictions[model] = wide.reindex(index=dates, columns=panel.tickers).to_numpy()
# Alpha scale per step comes from the refit audit of the same run.
audit = pd.read_csv(signal_dir / "timing_audit.csv", parse_dates=["refit_date"])
scales = np.zeros(len(test_ids))
for step in range(len(test_ids)):
    if step % config.refit_weeks == 0:
        row = audit.iloc[step // config.refit_weeks]
        assert row.refit_date == dates[step], (row.refit_date, dates[step])
    scales[step] = audit.iloc[step // config.refit_weeks].weekly_residual_scale

risk_models = [SampleRisk(), LedoitWolfRisk(),
               PCAFactorRisk(panel, k=3), PCAFactorRisk(panel, k=5),
               ConditionalAutoencoderRisk(panel, k=3, hidden=(), seeds=seeds, name="ca_linear_k3"),
               ConditionalAutoencoderRisk(panel, k=5, hidden=(), seeds=seeds, name="ca_linear_k5"),
               ConditionalAutoencoderRisk(panel, k=3, hidden=(16,), seeds=seeds, name="ca_deep_k3"),
               ConditionalAutoencoderRisk(panel, k=5, hidden=(16,), seeds=seeds, name="ca_deep_k5")]
if args.k_check:
    k = args.k_check
    risk_models = [LedoitWolfRisk(), PCAFactorRisk(panel, k=k),
                   ConditionalAutoencoderRisk(panel, k=k, hidden=(), seeds=seeds, name=f"ca_linear_k{k}"),
                   ConditionalAutoencoderRisk(panel, k=k, hidden=(16,), seeds=seeds, name=f"ca_deep_k{k}")]
strategies = ["ml_ensemble", "mlp_ens", "gru_12w_ens"]

bts, audits, risks, perfs, fit_info = [], [], [], [], []
for model in risk_models:
    t0 = time.perf_counter()
    audited = AuditedRisk(model, panel)
    bt, _, profiles, risk = backtest(panel, test_ids, predictions, scales, config, strategies,
                                     risk_model=audited)
    bt["risk_model"], risk["risk_model"] = model.name, model.name
    perf = summarize(bt, profiles)
    perf["risk_model"] = model.name
    bts.append(bt), risks.append(risk), perfs.append(perf.reset_index())
    audits.append(pd.DataFrame(audited.rows))
    fit_info += model.fit_info()
    print(f"  {model.name:14s} {time.perf_counter() - t0:6.1f}s", flush=True)

bt_all = pd.concat(bts)
bt_all.to_csv(out / "backtest.csv.gz", index=False)
perf_all = pd.concat(perfs)
perf_all.to_csv(out / "performance.csv", index=False)
risk_all = pd.concat(risks)

# Risk-model quality independent of alpha: predictive likelihood, calibration and conditioning.
loglik = pd.concat(audits)
quality = loglik.groupby("risk_model").loglik_per_name.agg(mean_loglik="mean", median_loglik="median")
mv = bt_all[bt_all.strategy == "min_variance"]
calib = mv.groupby("risk_model").apply(lambda g: pd.Series({
    "minvar_realized_vol": g["return"].std(ddof=1) * np.sqrt(52),
    "minvar_predicted_vol": g.pred_vol.mean(),
    "minvar_vol_ratio": g["return"].std(ddof=1) * np.sqrt(52) / g.pred_vol.mean(),
    "minvar_sharpe": (g["return"] - g.rf).mean() / (g["return"] - g.rf).std(ddof=1) * np.sqrt(52),
    "minvar_turnover": g.rebalance_turnover.mean()}), include_groups=False)
cond = risk_all.groupby("risk_model").condition_number.median().rename("median_condition_number")
quality = quality.join(calib).join(cond)
order = [m.name for m in risk_models]
quality = quality.loc[order]
quality.to_csv(out / "risk_quality.csv")

# Paired weekly comparison of predictive log-likelihood (same weeks, same names).
loglik.to_csv(out / "loglik_by_week.csv", index=False)
wide = loglik.pivot(index="signal_date", columns="risk_model", values="loglik_per_name")[order]
pairs = [(m, "ledoit_wolf") for m in order if m not in ("ledoit_wolf", "sample")]
pairs += [("ca_linear_k3", "pca_k3"), ("ca_deep_k3", "pca_k3"), ("ca_deep_k5", "pca_k5"),
          ("ca_linear_k5", "pca_k5"), ("ca_deep_k3", "ca_linear_k3"), ("ca_deep_k5", "ca_linear_k5")]
pairs = [(a, b) for a, b in pairs if a in wide.columns and b in wide.columns]
if args.k_check:
    k = args.k_check
    pairs = [(f"pca_k{k}", "ledoit_wolf"), (f"ca_linear_k{k}", "ledoit_wolf"), (f"ca_deep_k{k}", "ledoit_wolf"),
             (f"ca_linear_k{k}", f"pca_k{k}"), (f"ca_deep_k{k}", f"pca_k{k}"), (f"ca_deep_k{k}", f"ca_linear_k{k}")]
rows = []
for a, b in pairs:
    d = (wide[a] - wide[b]).dropna()
    rows.append({"model": a, "versus": b, "weeks": len(d), "mean_loglik_diff": d.mean(),
                 "t_stat": d.mean() / d.std(ddof=1) * np.sqrt(len(d)),
                 "share_weeks_better": (d > 0).mean()})
pd.DataFrame(rows).to_csv(out / "loglik_paired.csv", index=False)
pd.DataFrame(fit_info).to_csv(out / "fit_info.csv", index=False)

# Paired tests vs the Ledoit-Wolf baseline, within each portfolio.
sig_rows = []
for strat in ["min_variance"] + strategies:
    base = bt_all[(bt_all.risk_model == "ledoit_wolf") & (bt_all.strategy == strat)]
    cands = {}
    for m in order:
        if m == "ledoit_wolf":
            continue
        g = bt_all[(bt_all.risk_model == m) & (bt_all.strategy == strat)].copy()
        g["strategy"] = m
        cands[m] = g
    frame = pd.concat([base.assign(strategy="ledoit_wolf")] + list(cands.values()))
    fam = significance_family(frame, list(cands), "ledoit_wolf", config, f"Risk model vs Ledoit-Wolf, portfolio={strat}")
    fam["portfolio"] = strat
    sig_rows.append(fam)
pd.concat(sig_rows).to_csv(out / "significance_vs_ledoit_wolf.csv", index=False)

pd.set_option("display.width", 220)
print(quality.round(4).to_string())
grid = perf_all.pivot_table(index="risk_model", columns="strategy", values="Sharpe").loc[order]
print(grid[["min_variance", "equal_weight", "ml_ensemble", "mlp_ens", "gru_12w_ens"]].round(3).to_string())
print(f"Completed in {time.perf_counter() - started:.0f}s; results: {out}", flush=True)
