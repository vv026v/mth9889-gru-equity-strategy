"""Build the slide figures from saved result files (no model is retrained)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 200, "savefig.transparent": True})

# 1. Equity curves of the v2 main run -------------------------------------------------------
bt = pd.read_csv(ROOT / "results" / "backtest.csv", parse_dates=["signal_date"])
curves = {"gru_12w_ens": ("GRU 12w (3 seeds)", BLUE, "-"), "ml_ensemble": ("ML ensemble", GREY, "-"),
          "equal_weight": ("Equal weight (1/N)", ORANGE, "-"), "min_variance": ("Min variance, no signal", PURPLE, "-"),
          "market_benchmark": ("Market", "black", "--")}
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for key, (label, color, style) in curves.items():
    g = bt[bt.strategy == key].sort_values("signal_date")
    ax.plot(g.signal_date, np.r_[1, (1 + g["return"]).cumprod()][1:], label=label, color=color, ls=style, lw=2)
ax.axvline(pd.Timestamp("2020-01-01"), color=RED, lw=1, ls=":")
ax.text(pd.Timestamp("2020-01-10"), ax.get_ylim()[0] + .02, "2020", color=RED, fontsize=9)
ax.set_ylabel("Growth of 1 (net of 10 bps)")
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "equity.png")
plt.close(fig)

# 2. Ablations: rank IC (main slide) and Sharpe vs the random-score null (backup) --------------------
sig = pd.read_csv(ROOT / "results_ablation_risk/ablation/signal_ablation.csv", index_col=0)
perf = pd.read_csv(ROOT / "results_ablation_risk/ablation/performance.csv", index_col=0)
# The no-refit variant was run but is left out of the slides (see results_ablation_risk/REPORT.md).
labels = {"full": "Full GRU", "drop_momentum": "drop momentum", "drop_reversal": "drop reversal",
          "drop_volatility": "drop volatility", "drop_technical": "drop technical",
          "drop_factor_betas": "drop factor betas", "mse_loss": "MSE loss",
          "permuted_labels": "Shuffled labels\n(null control)"}
order = list(labels)[::-1]
se = sig.ensemble_ic_std / np.sqrt(sig.ensemble_ic_dates)
y = np.arange(len(order))
colors = [RED if k == "permuted_labels" else BLUE if k == "full" else GREY for k in order]

fig, ax = plt.subplots(figsize=(6.2, 3.1))
ax.barh(y, sig.loc[order, "ensemble_mean_rank_ic"], xerr=1.96 * se.loc[order], color=colors, alpha=.9,
        error_kw=dict(lw=1.3, capsize=2.5))
ax.axvline(0, color="black", lw=.9)
ax.axvline(sig.loc["full", "ensemble_mean_rank_ic"], color=BLUE, lw=1, ls=":")
ax.set_yticks(y, [labels[k] for k in order], fontsize=10)
ax.set_xlabel("Mean weekly rank IC over 107 test weeks (bars: 95% CI)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "ablation.png")
plt.close(fig)

null = perf[perf.index.str.startswith("random_")].Sharpe
fig, ax = plt.subplots(figsize=(7.0, 3.5))
ax.axvspan(null.min(), null.max(), color=ORANGE, alpha=.18, label="20 random-score portfolios: range")
ax.axvspan(null.mean() - null.std(), null.mean() + null.std(), color=ORANGE, alpha=.35, label="mean $\\pm$ 1 sd")
ax.scatter(perf.loc[order, "Sharpe"], y, color=colors, zorder=3, s=55)
ax.set_yticks(y, [labels[k] for k in order], fontsize=10)
ax.set_xlabel("Net Sharpe ratio", fontsize=10)
ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(OUT / "ablation_sharpe.png")
plt.close(fig)

# 3. Risk models: out-of-sample likelihood gain over Ledoit-Wolf --------------------------------
ll = pd.read_csv(ROOT / "results_ablation_risk/covariance/loglik_by_week.csv", parse_dates=["signal_date"])
wide = ll.pivot(index="signal_date", columns="risk_model", values="loglik_per_name")
names = {"pca_k3": "PCA\nK=3", "pca_k5": "PCA\nK=5", "ca_linear_k3": "AE lin\nK=3",
         "ca_linear_k5": "AE lin\nK=5", "ca_deep_k3": "AE deep\nK=3", "ca_deep_k5": "AE deep\nK=5"}
diff = pd.DataFrame({k: wide[k] - wide["ledoit_wolf"] for k in names})
mean, se = diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))
fig, ax = plt.subplots(figsize=(4.6, 2.9))
colors = [GREY, GREY, BLUE, BLUE, BLUE, BLUE]
ax.bar(range(len(names)), mean, yerr=1.96 * se, color=colors, capsize=3, alpha=.9)
ax.axhline(0, color="black", lw=.8)
ax.set_xticks(range(len(names)), list(names.values()), fontsize=9)
ax.set_ylabel("Log-likelihood per name\nvs Ledoit-Wolf (95% CI)")
fig.tight_layout()
fig.savefig(OUT / "loglik.png")
plt.close(fig)

# 4. Same alpha, different risk model: Sharpe barely moves -------------------------------------
cp = pd.read_csv(ROOT / "results_ablation_risk/covariance/performance.csv")
grid = cp.pivot_table(index="risk_model", columns="strategy", values="Sharpe")
order = ["sample", "ledoit_wolf", "pca_k3", "pca_k5", "ca_linear_k3", "ca_linear_k5", "ca_deep_k3", "ca_deep_k5"]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
# MLP and ML ensemble are flat in the same way; they stay in the backup table and the report.
for col, color, label in [("gru_12w_ens", BLUE, "GRU 12w"), ("min_variance", PURPLE, "No signal (min var)")]:
    ax.plot(range(len(order)), grid.loc[order, col], "o-", color=color, label=label, lw=1.8)
ax.axhline(grid.loc["ledoit_wolf", "equal_weight"], color=ORANGE, ls="--", label="Equal weight")
ax.set_xticks(range(len(order)), ["sample", "LW", "PCA\nK=3", "PCA\nK=5", "AE lin\nK=3", "AE lin\nK=5", "AE deep\nK=3", "AE deep\nK=5"], fontsize=8)
ax.set_ylabel("Net Sharpe")
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0), columnspacing=1.0, handlelength=1.6)
fig.tight_layout()
fig.savefig(OUT / "risk_grid.png")
plt.close(fig)
print("figures:", sorted(p.name for p in OUT.iterdir()))


# 5. Relative to equal weight (theirs, regenerated with our palette) -----------------------------------
bt = pd.read_csv(ROOT / "results" / "backtest.csv", parse_dates=["signal_date"])
def wealth(name):
    g = bt[bt.strategy == name].sort_values("signal_date")
    return pd.Series((1 + g["return"]).cumprod().to_numpy(), index=g.signal_date)
ew = wealth("equal_weight")
series = [("gru_12w_ens", "GRU 12w (3 seeds)", BLUE, 2.4), ("mlp_ens", "MLP (3 seeds)", GREEN, 1.6),
          ("ml_ensemble", "ML ensemble", GREY, 1.6), ("min_variance", "Min variance", PURPLE, 1.6)]
fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.axhline(0, color=ORANGE, ls="--", lw=1.4, label="Equal weight")
for key, label, color, lw in series:
    rel = wealth(key) / ew - 1
    ax.plot(rel.index, rel * 100, color=color, lw=lw, label=f"{label}  {rel.iloc[-1] * 100:+.1f}%")
ax.axvline(pd.Timestamp("2020-01-01"), color=RED, lw=1, ls=":")
ax.set_ylabel("Wealth vs equal weight (%)")
ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
fig.tight_layout()
fig.savefig(OUT / "relative.png")
plt.close(fig)

# 6. Seeds and windows: IC and Sharpe (theirs) ----------------------------------------------------------
sm = pd.read_csv(ROOT / "results" / "signal_metrics.csv").set_index("model")
pf = pd.read_csv(ROOT / "results" / "performance.csv").set_index("strategy")
rows = [("ml_ensemble", "ML ensemble", GREY, "ml_ensemble"), ("mlp_seed42", "MLP seed 42", GREEN, "mlp_seed42"),
        ("mlp_ens", "MLP, 3 seeds", GREEN, "mlp_ens"), ("gru_4w_seed42", "GRU 4w seed 42", BLUE, "gru_4w_seed42"),
        ("gru_12w_seed42", "GRU 12w seed 42", BLUE, "gru_12w_seed42"), ("gru_26w_seed42", "GRU 26w seed 42", BLUE, "gru_26w_seed42"),
        ("gru_12w_seed7", "GRU 12w seed 7", BLUE, "gru_12w_seed7"), ("gru_12w_seed2026", "GRU 12w seed 2026", BLUE, "gru_12w_seed2026"),
        ("gru_12w_ens", "GRU 12w, 3 seeds", BLUE, "gru_12w_ens")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
y = np.arange(len(rows))[::-1]
for yi, (key, label, color, pkey) in zip(y, rows):
    a1.barh(yi, sm.loc[key, "mean_rank_ic"], color=color, alpha=.9)
    a1.text(sm.loc[key, "mean_rank_ic"] + .001, yi, f"{sm.loc[key, 'mean_rank_ic']:.3f}", va="center", fontsize=8)
    a2.barh(yi, pf.loc[pkey, "Sharpe"], color=color, alpha=.9)
    a2.text(pf.loc[pkey, "Sharpe"] + .005, yi, f"{pf.loc[pkey, 'Sharpe']:.2f}", va="center", fontsize=8)
a1.set_yticks(y, [r[1] for r in rows])
a1.set_xlabel("Mean within-date rank IC")
a2.set_xlabel("Net Sharpe ratio")
fig.tight_layout()
fig.savefig(OUT / "seeds_windows.png")
plt.close(fig)

# 7. Forest plot of paired mean-return differences (theirs) ---------------------------------------------
sg = pd.read_csv(ROOT / "results" / "significance.csv")
names = {"mlp_ens": ("MLP vs ML", GREEN), "gru_12w_ens": ("GRU vs ML", BLUE), "gru_ml_blend": ("Blend vs ML", GREY)}
namesB = {"ml_ensemble": ("ML vs min variance", GREY), "mlp_ens": ("MLP vs min variance", GREEN), "gru_12w_ens": ("GRU vs min variance", BLUE)}
fig, ax = plt.subplots(figsize=(6.4, 3.5))
ypos, ticks, labels = 0, [], []
for fam, mapping in (("A", names), ("B", namesB)):
    sub = sg[sg.family.str.startswith(fam)]
    for key, (label, color) in mapping.items():
        row = sub[sub.strategy == key].iloc[0]
        ax.plot([row.mean_ci_low * 100, row.mean_ci_high * 100], [ypos, ypos], color=color, lw=3, alpha=.5)
        ax.plot(row.annual_mean_difference * 100, ypos, "o", color=color, ms=8)
        ax.text(8.6, ypos, f"{row.annual_mean_difference * 100:+.1f}%  p {row.holm_p_value:.2f}", va="center", fontsize=9.5)
        ticks.append(ypos); labels.append(label); ypos -= 1
    ypos -= .6
ax.axvline(0, color="black", lw=.8)
ax.set_yticks(ticks, labels)
ax.set_xlim(-16.5, 14.5)
ax.set_xlabel("Annualized mean-return difference, 95% CI (%)", fontsize=10)
ax.grid(axis="y", alpha=0)
fig.tight_layout()
fig.savefig(OUT / "forest.png")
plt.close(fig)

# 8. Diagnostics: the strongest pre-test features by period (needs scripts/diagnose_signal.py first) -----
bp = pd.read_csv(ROOT / "results_diagnostics" / "feature_ic_by_period.csv")
pre = bp[bp.period == "pre_test"].set_index("feature")
top = pre.ic_t_stat.abs().sort_values(ascending=False).index[:6]
pretty = {"rev_2w": "2-week reversal", "rev_1w": "1-week reversal", "beta_Mkt-RF": "Market beta",
          "dist_ma_10w": "Distance to 10-week MA", "mom_4w": "4-week momentum", "beta_RMW": "Profitability beta"}
# Middle grey is #8C8C8C, not GREY: blue vs #7F7F7F is below the normal-vision separation floor.
periods = [("pre_test", "2000 - Oct 2018 (learned from)", BLUE, .24), ("test_2018_2019", "Test: Nov 2018 - 2019", "#8C8C8C", 0),
           ("test_2020", "Test: 2020", RED, -.24)]
fig, ax = plt.subplots(figsize=(7.6, 3.7))
ypos = np.arange(len(top))[::-1]
for key, label, color, off in periods:
    sub = bp[bp.period == key].set_index("feature").loc[top]
    half = 1.96 * (sub.mean_rank_ic / sub.ic_t_stat).abs()
    ax.hlines(ypos + off, sub.mean_rank_ic - half, sub.mean_rank_ic + half, color=color, lw=2, alpha=.45)
    ax.plot(sub.mean_rank_ic, ypos + off, "o", color=color, ms=7, mec="white", mew=1.2, label=label)
ax.axvline(0, color="black", lw=.8)
ax.set_yticks(ypos, [pretty.get(f, f) for f in top])
ax.set_xticks(np.arange(-.10, .101, .05))
ax.set_xlabel("Mean weekly rank IC with next-week residual return (95% CI)")
ax.grid(axis="y", alpha=0)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(.42, 1.0))
fig.tight_layout()
fig.savefig(OUT / "ic_flip.png")
plt.close(fig)
print("figures:", sorted(p.name for p in OUT.iterdir()))
