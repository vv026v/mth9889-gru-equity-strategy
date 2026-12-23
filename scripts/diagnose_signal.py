"""Why did neither memory (GRU) nor nonlinearity (trees, MLP) help? Four diagnostics computed from
the data and the saved v2 / Rose results; no model is retrained. Output: results_diagnostics/.

    python scripts/diagnose_signal.py
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.ablation import FEATURE_GROUPS
from equity.config import Config
from equity.data import load_panel
from equity.metrics import performance
from equity.models import AlphaNet

OUT = ROOT / "results_diagnostics"
OUT.mkdir(exist_ok=True)
config = Config()
panel = load_panel(ROOT / "data", config)
x, y, dates = panel.x, panel.y, panel.dates
test_start, test_end = pd.Timestamp(config.test_start), pd.Timestamp(config.test_end)


def rank_ic(a, b, min_names=20):
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < min_names:
        return np.nan
    ra, rb = pd.Series(a[keep]).rank(), pd.Series(b[keep]).rank()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return ra.corr(rb)


def summary(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return v.mean(), v.mean() / v.std(ddof=1) * np.sqrt(len(v)), len(v)


def group_of(name):
    return next((g for g, prefixes in FEATURE_GROUPS.items() if name.startswith(prefixes)), "other")


periods = {
    "pre_test": np.where(dates < test_start)[0],
    "train_span_before_test": np.where((dates >= test_start - pd.Timedelta(weeks=config.train_weeks)) & (dates < test_start))[0],
    "test_2018_2019": np.where((dates >= test_start) & (dates < pd.Timestamp("2020-01-01")))[0],
    "test_2020": np.where((dates >= pd.Timestamp("2020-01-01")) & (dates <= test_end))[0],
}
pre = periods["pre_test"]
STALE = 11  # the oldest step of a 12-week GRU window is 11 weeks before the signal date

# 1-3. Feature persistence, predictive strength, and stability across periods -----------------------
rows, by_period = [], []
for j, name in enumerate(panel.feature_names):
    lag1 = [rank_ic(x[t, :, j], x[t - 1, :, j]) for t in pre if t >= 1]
    lag_stale = [rank_ic(x[t, :, j], x[t - STALE, :, j]) for t in pre if t >= STALE]
    ic_mean, ic_t, n = summary([rank_ic(x[t, :, j], y[t]) for t in pre])
    old_mean, old_t, _ = summary([rank_ic(x[t - STALE, :, j], y[t]) for t in pre if t >= STALE])
    rows.append(dict(feature=name, group=group_of(name), lag1_rank_autocorr=np.nanmean(lag1),
                     lag11_rank_autocorr=np.nanmean(lag_stale), ic_pre_test=ic_mean, ic_t_pre_test=ic_t,
                     ic_of_11w_old_value=old_mean, ic_t_of_11w_old_value=old_t, weeks=n))
    for period, idx in periods.items():
        m, t, n = summary([rank_ic(x[i, :, j], y[i]) for i in idx])
        by_period.append(dict(feature=name, period=period, mean_rank_ic=m, ic_t_stat=t, weeks=n))
features = pd.DataFrame(rows).set_index("feature")
by_period = pd.DataFrame(by_period)
features.to_csv(OUT / "feature_diagnostics.csv", float_format="%.5f")
by_period.to_csv(OUT / "feature_ic_by_period.csv", index=False, float_format="%.5f")
label_lag1 = float(np.nanmean([rank_ic(y[t], y[t - 1]) for t in pre if t >= 1]))
wide = by_period.pivot(index="feature", columns="period", values="mean_rank_ic")
wide_t = by_period.pivot(index="feature", columns="period", values="ic_t_stat")
top = features.ic_t_pre_test.abs().sort_values(ascending=False).index[:6]
flipped_2020 = [f for f in top if np.sign(wide.loc[f, "test_2020"]) != np.sign(wide.loc[f, "pre_test"])]

# Model-level signal, capacity and the shuffled-label control ---------------------------------------
sm = pd.read_csv(ROOT / "results" / "signal_metrics.csv").set_index("model")
abl = pd.read_csv(ROOT / "results_ablation_risk" / "ablation" / "signal_ablation.csv").set_index("variant")
gru = AlphaNet(len(panel.feature_names), hidden=config.hidden_size, kind="gru")
mlp = AlphaNet(len(panel.feature_names), hidden=config.hidden_size, kind="mlp")
n_params = {k: sum(p.numel() for p in m.parameters()) for k, m in (("gru", gru), ("mlp", mlp))}
ml_members = sm.loc[["elasticnet", "random_forest", "xgboost"], "mean_rank_ic"]
mlp_seeds = sm.loc[[m for m in sm.index if m.startswith("mlp_seed")], "mean_rank_ic"]
gru_seeds = sm.loc[[m for m in sm.index if m.startswith("gru_12w_seed")], "mean_rank_ic"]
best_ic = sm.loc[["ml_ensemble", "mlp_ens", "gru_12w_ens"], "mean_rank_ic"].max()
null_ic_se = 1 / np.sqrt(len(panel.tickers) - 1)

# 4. Portfolio overlap, regime split and statistical power -------------------------------------------
NAMES = {"gru_12w_ens": "GRU 12w, 3 seeds", "mlp_ens": "MLP, 3 seeds", "ml_ensemble": "ML ensemble",
         "gru_ml_blend": "GRU + ML blend", "equal_weight": "Equal weight", "min_variance": "Min variance",
         "market_benchmark": "Market"}
bt = pd.read_csv(ROOT / "results" / "backtest.csv", parse_dates=["signal_date"])
rets = bt.pivot(index="signal_date", columns="strategy", values="return")
w = pd.read_csv(ROOT / "results" / "weights.csv.gz").pivot_table(index=["signal_date", "ticker"], columns="strategy",
                                                                  values="weight", fill_value=0.0)
holdings = (w > 1e-4).groupby(level="signal_date").sum().mean()
regime = []
for key, label in NAMES.items():
    g = bt[bt.strategy == key]
    row = {"strategy": label, "holdings": holdings.get(key, np.nan)}
    for period, sel in (("before_2020", g.signal_date < "2020-01-01"), ("in_2020", g.signal_date >= "2020-01-01")):
        row[f"sharpe_{period}"] = performance(g.loc[sel, "return"], g.loc[sel, "rf"])["Sharpe"]
        row[f"weeks_{period}"] = int(sel.sum())
    regime.append(row)
regime = pd.DataFrame(regime).set_index("strategy")
regime.to_csv(OUT / "sharpe_by_period.csv", float_format="%.4f")
learned = ["GRU 12w, 3 seeds", "MLP, 3 seeds", "ML ensemble", "GRU + ML blend"]
pairs = [("gru_12w_ens", "ml_ensemble"), ("gru_12w_ens", "mlp_ens"), ("gru_12w_ens", "equal_weight"),
         ("gru_12w_ens", "min_variance")]
overlap = []
for a, b in pairs:
    shared = np.minimum(w[a], w[b]).groupby(level="signal_date").sum().mean()
    diff = rets[a] - rets[b]
    overlap.append(dict(pair=f"{NAMES[a]} vs {NAMES[b]}", holdings_overlap=shared, return_correlation=rets[a].corr(rets[b]),
                        tracking_error=diff.std(ddof=1) * np.sqrt(52)))
overlap = pd.DataFrame(overlap)
overlap.to_csv(OUT / "portfolio_overlap.csv", index=False, float_format="%.4f")

sig = pd.read_csv(ROOT / "results" / "significance.csv")
weeks = rets.shape[0]
power = []
for strategy in ("gru_12w_ens", "mlp_ens"):
    r = sig[(sig.family.str.startswith("A")) & (sig.strategy == strategy)].iloc[0]
    ir = r.annual_mean_difference / r.tracking_error
    power.append(dict(comparison=f"{strategy} vs ml_ensemble", annual_mean_difference=r.annual_mean_difference,
                      tracking_error=r.tracking_error, information_ratio=ir, t_stat_now=ir * np.sqrt(weeks / 52),
                      years_for_t2_if_edge_is_real=(2 / ir) ** 2 if ir > 0 else np.nan))
weekly_ic = pd.read_csv(ROOT / "results_ablation_risk" / "ablation" / "weekly_ic.csv", index_col=0)
diff_sd = {c: (weekly_ic[c] - weekly_ic["full"]).std(ddof=1) for c in weekly_ic.columns if c != "full"}
weeks_for = {c: (2 * s / 0.01) ** 2 for c, s in diff_sd.items()}  # detect a 0.01 IC gain at t = 2
for c, n in weeks_for.items():
    power.append(dict(comparison=f"IC gain of 0.01, {c} vs full GRU", weekly_ic_difference_sd=diff_sd[c],
                      weeks_for_t2=n, years_for_t2_if_edge_is_real=n / 52))
power = pd.DataFrame(power)
power.to_csv(OUT / "power.csv", index=False, float_format="%.4f")

g_ml = power.iloc[0]
ic_years = power.years_for_t2_if_edge_is_real.iloc[2:]
ov = overlap.set_index("pair")
headline = dict(
    label_lag1_rank_autocorr=label_lag1, median_feature_lag1=features.lag1_rank_autocorr.median(),
    median_feature_lag11=features.lag11_rank_autocorr.median(),
    features_t_above_2_pre_test=int((features.ic_t_pre_test.abs() > 2).sum()),
    features_t_above_2_train_span=int((wide_t["train_span_before_test"].abs() > 2).sum()),
    mean_abs_feature_ic=features.ic_pre_test.abs().mean(), best_model_ic=best_ic, best_model_r2=best_ic ** 2,
    gru_parameters=n_params["gru"], rows_per_refit=config.train_weeks * len(panel.tickers), flipped_in_2020=flipped_2020,
    learned_sharpe_2020_max=regime.loc[learned, "sharpe_in_2020"].max(),
    mean_holdings_learned=regime.loc[learned, "holdings"].mean(), gru_vs_ml_t=g_ml.t_stat_now, gru_vs_ml_years_for_t2=g_ml.years_for_t2_if_edge_is_real,
    ic_gain_years_min=ic_years.min(), ic_gain_years_max=ic_years.max())
(OUT / "diagnostics.json").write_text(json.dumps(headline, indent=2, default=float))

# Report ---------------------------------------------------------------------------------------------
def fmt_ic(f, period):
    return f"{wide.loc[f, period]:+.3f} ({wide_t.loc[f, period]:+.1f})"


slow = features.sort_values("lag1_rank_autocorr", ascending=False)
slow_names = ", ".join(f"`{f}`" for f in slow.index[:5])
fast = features[features.group.isin(["reversal", "momentum", "technical"])]
sign_flip_old = [f for f in fast.index if np.sign(fast.loc[f, "ic_of_11w_old_value"]) != np.sign(fast.loc[f, "ic_pre_test"])
                 and abs(fast.loc[f, "ic_t_pre_test"]) > 2]
flip_rows = "\n".join(
    f"| `{f}` | {fmt_ic(f, 'pre_test')} | {fmt_ic(f, 'train_span_before_test')} | {fmt_ic(f, 'test_2018_2019')} | "
    f"{fmt_ic(f, 'test_2020')} |" for f in top)
feat_rows = "\n".join(
    f"| `{f}` | {r.group} | {r.lag1_rank_autocorr:.2f} | {r.lag11_rank_autocorr:.2f} | {r.ic_pre_test:+.3f} | "
    f"{r.ic_t_pre_test:+.1f} | {r.ic_of_11w_old_value:+.3f} |" for f, r in slow.iterrows())
ov_rows = "\n".join(f"| {p} | {r.holdings_overlap:.0%} | {r.return_correlation:.3f} | "
                    f"{r.tracking_error:.1%} |" for p, r in ov.iterrows())
regime_rows = "\n".join(f"| {s} | {'' if np.isnan(r.holdings) else f'{r.holdings:.0f}'} | {r.sharpe_before_2020:+.2f} | {r.sharpe_in_2020:+.2f} |"
                        for s, r in regime.iterrows())
ic_weeks = by_period.groupby("period").weeks.max()
report = f"""# Why neither memory nor nonlinearity helped

The GRU (history + nonlinearity), the MLP (nonlinearity only) and the tree ensemble all land within noise of
each other, and none beats equal weight. This note measures why, from the data and the saved results
(`python scripts/diagnose_signal.py`; nothing is retrained). There are four reasons, and they compound.

Throughout, IC is the within-date Spearman correlation between a feature (or model score) and the next
week's FF5-residual label, averaged over weeks; t is its mean divided by its standard error across weeks.
"Pre-test" runs from {dates[pre[0]].date()} to {dates[pre[-1]].date()} ({ic_weeks['pre_test']} weeks with
features and a label); the "3 years before the test" is the {ic_weeks['train_span_before_test']} weeks a first
refit would see.

## 1. The signal is real but tiny, and the target is almost pure noise

- The average feature has |IC| = **{headline['mean_abs_feature_ic']:.3f}**. Over the pre-test weeks only
  **{headline['features_t_above_2_pre_test']} of {len(features)}** features reach |t| > 2, and in the 3 years a
  refit actually trains on, only **{headline['features_t_above_2_train_span']}** (see section 3).
- The best model IC in the test is {best_ic:.3f}, so the models explain roughly IC² ≈ **{best_ic ** 2:.2%}** of the
  variance of next week's residual return. The label has no persistence (lag-1 rank autocorrelation
  {label_lag1:+.3f}).
- One week's IC has a standard deviation of {sm.loc['gru_12w_ens', 'ic_std']:.2f} for the GRU, against
  {null_ic_se:.2f} if the {len(panel.tickers)} stocks were independent: common sector and style shocks make
  each week a smaller sample than it looks.
- Capacity is large relative to the information: the GRU has {n_params['gru']:,} parameters (MLP
  {n_params['mlp']:,}), and each refit sees {config.train_weeks} weekly cross-sections of {len(panel.tickers)} stocks.
- The evidence of noise-fitting: the linear ElasticNet has the best IC of the three classical members
  ({ml_members['elasticnet']:.3f} vs random forest {ml_members['random_forest']:.3f}, XGBoost
  {ml_members['xgboost']:.3f}); the MLP's seeds span {mlp_seeds.min():.3f}–{mlp_seeds.max():.3f}, wider than the
  gap between model families; and the GRU (IC {abl.loc['full', 'ensemble_mean_rank_ic']:.4f}) cannot be told
  apart from the same GRU trained on shuffled labels ({abl.loc['permuted_labels', 'ensemble_mean_rank_ic']:.4f};
  `results_ablation_risk/REPORT.md`).

## 2. The history was already in the features

The 21 inputs are themselves summaries of the past (momentum over 4–52 weeks, volatility over 4–26 weeks,
52-week betas, moving-average distances). The median feature has a week-to-week rank correlation of
**{headline['median_feature_lag1']:.2f}**, and still {headline['median_feature_lag11']:.2f} after 11 weeks, so a
12-week sequence mostly repeats the same numbers. The slowest ({slow_names}) barely move at all.

The part that does change is the short-horizon block, and its history has a known shape: recent weeks
reverse, older weeks continue. For {", ".join(f"`{f}`" for f in sign_flip_old) or "none"}, the value from
11 weeks ago predicts with the opposite sign to today's. That term structure is a linear combination of the
multi-horizon momentum features every model already sees (12-week minus 4-week momentum is roughly weeks
5–12), so the GRU's memory had little new to read. Consistent with this, 4-, 12- and 26-week windows
perform alike (IC {sm.loc['gru_4w_seed42', 'mean_rank_ic']:.3f}, {sm.loc['gru_12w_seed42', 'mean_rank_ic']:.3f},
{sm.loc['gru_26w_seed42', 'mean_rank_ic']:.3f} for seed 42).

| Feature | Group | Lag-1 corr | Lag-11 corr | IC, pre-test | IC t | IC of 11-week-old value |
|---|---|---:|---:|---:|---:|---:|
{feat_rows}

## 3. The relationships changed in the test period

The six strongest pre-test features, IC (t) by period:

| Feature | 2000–2018 | 3 years before test | Nov 2018–2019 | 2020 |
|---|---:|---:|---:|---:|
{flip_rows}

Two things stand out. First, even before the test the 3-year training window shows little: only
`beta_Mkt-RF` clears |t| > 2 there. Second, {len(flipped_2020)} of these 6 changed sign in 2020: short-term
reversal stopped working, recent 4-week winners kept winning, and high-beta stocks did better on a residual
basis. Each test-period IC is noisy on its own (|t| ≤ 2 over {ic_weeks['test_2018_2019']} and {ic_weeks['test_2020']} weeks), but the pattern is shared. A model
that learned the earlier relationships was positioned the wrong way, and a more flexible model only fits the
old regime more precisely. The portfolios show the same split (net Sharpe, `sharpe_by_period.csv`):

| Strategy | Names held | Sharpe before 2020 | Sharpe in 2020 |
|---|---:|---:|---:|
{regime_rows}

## 4. The portfolio dilutes what is left, and 107 weeks cannot measure it

| Pair | Holdings overlap | Weekly return correlation | Tracking error |
|---|---:|---:|---:|
{ov_rows}

Long-only with a 2% cap, every learned model holds about {headline['mean_holdings_learned']:.0f} names, mostly the same ones, and most of the return is
market and style exposure that the factor-neutral label never saw. The GRU's {g_ml.annual_mean_difference:+.1%} a
year over the ML ensemble, against {g_ml.tracking_error:.1%} tracking error, is t ≈ **{g_ml.t_stat_now:.1f}**. Even
if that edge were real, reaching t = 2 would take about **{g_ml.years_for_t2_if_edge_is_real:.0f} years** of weekly
data. Detecting an IC gain of 0.01 between two GRU variants would take {ic_years.min():.0f}–{ic_years.max():.0f}
years (`power.csv`). So "not significant" here means the test cannot see edges this small, not that the
models are identical.

## What would settle it

- A positive control: plant a known temporal, nonlinear signal of realistic size (IC ≈ 0.03) in synthetic
  labels and check whether the GRU recovers it and whether 107 weeks detect it. That separates "nothing to
  find" from "cannot measure it".
- Inputs the features do not already summarize (raw daily return sequences), a longer point-in-time test,
  and a wider universe for more independent bets per week.

Files: `feature_diagnostics.csv`, `feature_ic_by_period.csv`, `sharpe_by_period.csv`,
`portfolio_overlap.csv`, `power.csv`, `diagnostics.json`.
"""
(OUT / "REPORT.md").write_text(report, encoding="utf-8")
print(json.dumps(headline, indent=2, default=float))
print("wrote", sorted(p.name for p in OUT.iterdir()))
