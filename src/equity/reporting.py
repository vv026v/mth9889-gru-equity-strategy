"""Generate an evidence-based report, plots, and an executed submission notebook."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from nbclient import NotebookClient

# Validated reference palette (dataviz skill): fixed categorical order, grey benchmarks.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
BENCH = {"equal_weight": "#666666", "market_benchmark": "#191919", "min_variance": "#a6a6a6"}
LABELS = {"ml_ensemble": "ML ensemble (baseline)", "mlp_ens": "MLP, 3-seed",
          "gru_12w_ens": "GRU 12w, 3-seed (primary)", "gru_ml_blend": "GRU + ML blend",
          "equal_weight": "Equal weight (1/N)", "min_variance": "Min variance (no alpha)",
          "market_benchmark": "Market (FF)"}
MODEL_COLOR = {"gru_12w_ens": SERIES[0], "ml_ensemble": SERIES[1], "mlp_ens": SERIES[2],
               "gru_ml_blend": SERIES[3]}


def _style():
    plt.rcParams.update({
        "figure.dpi": 150, "font.size": 10, "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 1, "legend.frameon": False, "legend.labelcolor": INK2,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.facecolor": "white"})


def _label(name):
    return LABELS.get(name, name)


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=8.5, color=INK, annotation_clip=False)


def _wealth(g):
    dates = pd.DatetimeIndex([g.entry_date.iloc[0]] + list(g.exit_date))
    return dates, np.r_[1, np.cumprod(1 + g["return"].to_numpy())]


def _plots(output, bt, perf, signal, alpha, attribution, learning, primary):
    _style()
    # 1. Wealth and drawdown: primary model vs the two naive benchmarks.
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[3, 2])
    for name, color in ((primary, SERIES[0]), ("equal_weight", BENCH["equal_weight"]),
                        ("market_benchmark", BENCH["market_benchmark"])):
        dates, wealth = _wealth(bt[bt.strategy == name])
        axes[0].plot(dates, wealth, color=color, label=_label(name))
        axes[1].plot(dates, wealth / np.maximum.accumulate(wealth) - 1, color=color, label=_label(name))
        _end_label(axes[0], dates[-1], wealth[-1], f"{wealth[-1]:.2f}")
    axes[0].set(title="Growth of $1 after 10 bps costs", ylabel="Wealth")
    axes[1].set(title="Drawdown from running peak", ylabel="Drawdown")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].legend(loc="upper left")
    fig.tight_layout(); fig.savefig(output / "equity_drawdown.png"); plt.close(fig)

    # 2. Cumulative return relative to equal weight (does any signal beat 1/N?).
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ew = bt[bt.strategy == "equal_weight"]
    _, ew_wealth = _wealth(ew)
    for name in ["ml_ensemble", "mlp_ens", primary, "min_variance"]:
        dates, wealth = _wealth(bt[bt.strategy == name])
        rel = wealth / ew_wealth - 1
        ax.plot(dates, rel, color=MODEL_COLOR.get(name, BENCH.get(name)), label=_label(name))
        _end_label(ax, dates[-1], rel[-1], f"{rel[-1]:+.1%}")
    ax.axhline(0, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("Equal weight = 0", (dates[len(dates) // 6], 0), xytext=(0, 6), textcoords="offset points",
                fontsize=8.5, color=INK2, ha="center")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set(title="Cumulative return relative to the equal-weight portfolio", ylabel="Relative wealth")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout(); fig.savefig(output / "relative_to_equal_weight.png"); plt.close(fig)

    # 3. Ablations: net Sharpe and mean rank IC, one measure per panel.
    order = [n for n in ["min_variance", "equal_weight", "ml_ensemble", "mlp_seed42", "mlp_ens",
                         "gru_4w_seed42", "gru_12w_seed42", "gru_26w_seed42", "gru_12w_seed7",
                         "gru_12w_seed2026", primary, "gru_ml_blend"] if n in perf.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    y = np.arange(len(order))
    sharpe = perf.loc[order, "Sharpe"].to_numpy()
    colors = [BENCH.get(n, SERIES[0]) for n in order]
    axes[0].barh(y, sharpe, height=.55, color=colors)
    ic = signal.reindex(order).mean_rank_ic.to_numpy()
    axes[1].barh(y, np.nan_to_num(ic), height=.55, color=[c if n not in BENCH else "none"
                                                         for c, n in zip(colors, order)])
    for ax, vals, fmt in ((axes[0], sharpe, "{:.2f}"), (axes[1], ic, "{:.3f}")):
        for yi, v in zip(y, vals):
            if np.isfinite(v):
                ax.annotate(fmt.format(v), (v, yi), xytext=(4 if v >= 0 else -4, 0),
                            textcoords="offset points", va="center",
                            ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
        ax.axvline(0, color=AXIS, lw=1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [_label(n) for n in order])
    axes[0].set_title("Net Sharpe ratio (grey = no-signal benchmark)")
    axes[1].set_title("Mean within-date rank IC")
    fig.tight_layout(); fig.savefig(output / "ablations.png"); plt.close(fig)

    # 4. Alpha-scaling sensitivity: Sharpe and diversification vs the IC prior.
    if alpha is not None:
        cats = list(dict.fromkeys(alpha.alpha_ic.astype(str)))
        x = np.arange(len(cats))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for name in ["ml_ensemble", "mlp_ens", primary]:
            g = alpha[alpha.strategy == name]
            g = g.set_index(g.alpha_ic.astype(str)).reindex(cats)
            axes[0].plot(x, g.Sharpe, marker="o", ms=6, mec="white", mew=2,
                         color=MODEL_COLOR[name], label=_label(name))
            axes[1].plot(x, g["MinVar Overlap"], marker="o", ms=6, mec="white", mew=2,
                         color=MODEL_COLOR[name], label=_label(name))
        for ax in axes:
            ax.set_xticks(x, [c if c.startswith("none") else f"IC = {c}" for c in cats])
            ax.set_xlabel("Expected-alpha scaling (weaker → stronger tilt)")
        axes[0].set_title("Net Sharpe")
        axes[1].set_title("Holdings overlap with the minimum-variance portfolio")
        axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        axes[0].legend(loc="best")
        fig.tight_layout(); fig.savefig(output / "alpha_scaling.png"); plt.close(fig)

    # 5. 2x2 attribution: which change moved performance, signals or portfolio?
    if attribution is not None:
        cells = [("v1", "v1 uncalibrated alpha"), ("v2", "v1 uncalibrated alpha"),
                 ("v1", "v2 IC-scaled alpha"), ("v2", "v2 IC-scaled alpha")]
        names = {("v1", "v1 uncalibrated alpha"): "v1 signals, v1 portfolio",
                 ("v2", "v1 uncalibrated alpha"): "v2 signals, v1 portfolio",
                 ("v1", "v2 IC-scaled alpha"): "v1 signals, v2 portfolio",
                 ("v2", "v2 IC-scaled alpha"): "v2 signals, v2 portfolio"}
        models = ["ml_ensemble", "mlp_ens", primary]
        fig, ax = plt.subplots(figsize=(10, 4.4))
        width = .18
        for i, cell in enumerate(cells):
            vals = [attribution[(attribution.signals == cell[0]) & (attribution.portfolio == cell[1]) &
                                (attribution.model == m)].Sharpe.iloc[0] for m in models]
            xs = np.arange(len(models)) + (i - 1.5) * (width + .02)
            ax.bar(xs, vals, width=width, color=SERIES[i], label=names[cell])
            for xv, v in zip(xs, vals):
                ax.annotate(f"{v:.2f}", (xv, v), xytext=(0, 3 if v >= 0 else -10),
                            textcoords="offset points", ha="center", fontsize=8, color=INK)
        ew = perf.loc["equal_weight", "Sharpe"]
        ax.axhline(ew, color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.annotate(f"Equal weight {ew:.2f}", (len(models) - .5, ew), xytext=(0, 4),
                    textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(np.arange(len(models)), [_label(m).replace(" (primary)", "") for m in models])
        ax.grid(axis="x", visible=False)
        ax.set(title="Net Sharpe: v1 vs v2 signals under each portfolio rule", ylabel="Net Sharpe")
        ax.legend(ncol=2, loc="upper left", fontsize=8.5)
        fig.tight_layout(); fig.savefig(output / "attribution.png"); plt.close(fig)

    # 6. Learning curve of the primary GRU's seed-42 member at the first refit.
    member = "gru_12w_seed42"
    first = learning.refit_date.iloc[0]
    g = learning[(learning.refit_date == first) & (learning.model == member)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(g.epoch, g.train_ic, color=SERIES[0], label="Training IC")
    ax.plot(g.epoch, g.validation_ic, color=SERIES[1], label="Validation IC")
    best = g.loc[g.validation_ic.idxmax()]
    ax.plot([best.epoch], [best.validation_ic], "o", ms=7, color=SERIES[1], mec="white", mew=2)
    _end_label(ax, best.epoch, best.validation_ic, f"selected epoch {int(best.epoch)}")
    ax.set(title=f"GRU (12w, seed 42) learning curve, refit {first}", xlabel="Epoch",
           ylabel="Mean within-date correlation")
    ax.legend(loc="best")
    fig.tight_layout(); fig.savefig(output / "learning_curve.png"); plt.close(fig)


def _pct(x):
    return f"{x:.2%}"


def _fmt_perf(perf, rows):
    cols = ["CAGR", "Sharpe", "Sortino", "Max Drawdown", "Calmar", "Win Rate", "Avg Turnover",
            "Names Held", "MinVar Overlap"]
    d = perf.reindex(rows)[[c for c in cols if c in perf.columns]].copy()
    for c in ("CAGR", "Max Drawdown", "Win Rate", "Avg Turnover"):
        d[c] = d[c].map(_pct)
    for c in ("Sharpe", "Sortino", "Calmar"):
        d[c] = d[c].map(lambda x: f"{x:.3f}")
    if "Names Held" in d:
        d["Names Held"] = d["Names Held"].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
    if "MinVar Overlap" in d:
        d["MinVar Overlap"] = d["MinVar Overlap"].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
    d.index = [_label(i) if i in LABELS else i for i in d.index]
    return d.to_markdown()


def _optional(path, **kw):
    return pd.read_csv(path, **kw) if path.exists() else None


def generate_report(root, output):
    root, output = Path(root), Path(output)
    config = json.loads((output / "config.json").read_text())
    info = json.loads((output / "diagnostics.json").read_text())
    perf = pd.read_csv(output / "performance.csv", index_col=0)
    sig = pd.read_csv(output / "significance.csv")
    signal = pd.read_csv(output / "signal_metrics.csv", index_col=0)
    bt = pd.read_csv(output / "backtest.csv", parse_dates=["signal_date", "entry_date", "exit_date"])
    learning = pd.read_csv(output / "learning_curves.csv")
    alpha = _optional(output / "alpha_scaling_sensitivity.csv")
    attribution = _optional(output / "attribution.csv")
    costs = pd.read_csv(output / "cost_sensitivity.csv")
    subperiods = pd.read_csv(output / "subperiods.csv")
    log = pd.read_csv(output / "training_log.csv")
    v1 = _optional(root / "results" / "v1_original_spec" / "performance.csv", index_col=0)
    v1_signal = _optional(root / "results" / "v1_original_spec" / "signal_metrics.csv", index_col=0)
    robust = _optional(root / "results" / "robustness_dollar_volume" / "performance.csv", index_col=0)
    robust_sig = _optional(root / "results" / "robustness_dollar_volume" / "significance.csv")
    primary = info["primary_model"]
    _plots(output, bt, perf, signal, alpha, attribution, learning, primary)

    a = sig[sig.family.str.startswith("A")].set_index("strategy")
    b = sig[sig.family.str.startswith("B")].set_index("strategy")
    p, ml, ew, mv, mkt = (perf.loc[k] for k in (primary, "ml_ensemble", "equal_weight",
                                                  "min_variance", "market_benchmark"))
    models = ["ml_ensemble", "mlp_ens", primary, "gru_ml_blend"]
    best_model = perf.loc[models, "Sharpe"].idxmax()
    beat_ew = [m for m in models if perf.loc[m, "Sharpe"] > ew.Sharpe]
    a_sig = [s for s in a.index if a.loc[s, "holm_p_value"] < .05]
    b_sig = [s for s in b.index if b.loc[s, "holm_p_value"] < .05 and b.loc[s, "annual_mean_difference"] > 0]

    headline = [
        f"- **Primary model** ({_label(primary).replace(' (primary)', '')}): net Sharpe **{p.Sharpe:.3f}**, CAGR **{_pct(p.CAGR)}**, "
        f"max drawdown {_pct(p['Max Drawdown'])}. Against the ML baseline (Sharpe {ml.Sharpe:.3f}) the "
        f"annualized mean-return difference is {a.loc[primary, 'annual_mean_difference']:+.2%} "
        f"(95% CI {a.loc[primary, 'mean_ci_low']:+.2%} to {a.loc[primary, 'mean_ci_high']:+.2%}, "
        f"Holm p = {a.loc[primary, 'holm_p_value']:.3f}).",
        f"- **Best learned signal by point estimate:** {_label(best_model).replace(' (primary)', '')} (Sharpe "
        f"{perf.loc[best_model, 'Sharpe']:.3f}). Planned model-vs-ML tests significant after Holm: "
        f"{', '.join(_label(s) for s in a_sig) if a_sig else 'none'}.",
        f"- **Naive benchmarks:** equal weight Sharpe {ew.Sharpe:.3f} (CAGR {_pct(ew.CAGR)}); "
        f"zero-alpha minimum variance {mv.Sharpe:.3f} (CAGR {_pct(mv.CAGR)}); market {mkt.Sharpe:.3f} "
        f"(CAGR {_pct(mkt.CAGR)}). Learned signals with a higher Sharpe than equal weight: "
        f"{', '.join(_label(m) for m in beat_ew) if beat_ew else 'none'}.",
        f"- **Does a signal add value over its own no-signal portfolio?** Signals whose mean-return gain over "
        f"minimum variance is significant after Holm: "
        f"{', '.join(_label(s) for s in b_sig) if b_sig else 'none'}.",
        f"- **The universe, not the model, drives most of the gap to the market:** equal weighting the "
        f"same 100 stocks trails the market by {mkt.CAGR - ew.CAGR:.1%} CAGR per year.",
    ]
    sp = subperiods.set_index(["strategy", "period"]).Sharpe
    if ("equal_weight", "2020") in sp.index and (primary, "2020") in sp.index:
        headline.append(
            f"- **Where it went wrong — 2020:** before 2020 the primary GRU's Sharpe was "
            f"{sp[(primary, 'pre_2020')]:.2f} versus {sp[('equal_weight', 'pre_2020')]:.2f} for equal weight; "
            f"in 2020 it was {sp[(primary, '2020')]:.2f} versus {sp[('equal_weight', '2020')]:.2f}. "
            f"Every learned signal had a negative 2020 Sharpe.")
    if v1 is not None:
        headline.append(
            f"- **v1 → v2:** the v1 primary (single-seed 12-week GRU, uncalibrated alpha) had Sharpe "
            f"{v1.loc['gru_12w_seed42', 'Sharpe']:.3f} and held ~50 names at the 2% cap every week. "
            f"See *Attribution* for how much of the change comes from signals versus portfolio construction.")

    changes = """| # | v1 issue (from review of the v1 run) | Evidence in v1 outputs | v2 change |
|---|---|---|---|
| 1 | Optimizer saturated: mean-variance collapsed to "top ~50 names at the 2% cap" | 49% of weights at the cap, 49% at zero, ~2% in between; a 1σ score implied ~150%/yr alpha, so risk terms were negligible | Grinold–Kahn scaling: alpha = IC × residual vol × z with a fixed prior **IC = 0.05**; sensitivity at 0.02 / 0.10 / v1 scaling |
| 2 | No naive benchmark; every strategy trailed the market by 5–11%/yr | Only the FF market factor was reported | **Equal-weight (1/N)** and **zero-alpha minimum-variance** portfolios with identical caps, dates and costs; test family B (signal vs its own no-signal portfolio) |
| 3 | ElasticNet predicted a constant in 5 of 9 refits | Validation MSE exactly 1.000 at the strongest penalty; 55 of 107 weeks had undefined IC | Penalty chosen by **validation rank IC**; an all-zero fit can never be selected; ensemble averages **standardized** member scores |
| 4 | IC summary bug | Undefined ICs were counted as negative (ElasticNet "positive IC fraction" 0.25 instead of 0.52) | Undefined IC dates are counted separately; IC t-statistic reported |
| 5 | Neural nets barely trained; early stopping chased noise | Median validation MSE ≈ 1.000 (= predicting zero); best epoch jumped 1↔20 | **Within-date correlation (IC) loss** on whole signal dates (8 dates per batch); early stopping on validation IC |
| 6 | Large seed sensitivity (Sharpe 0.23–0.34 across seeds) | Primary was a single seed | Primary = **3-seed ensemble** (seeds fixed in v1: 42 / 7 / 2026); MLP control is also a 3-seed ensemble |
| 7 | Most recent 26 weeks used only for validation | Models always ≥ 6 months stale | After selection, **refit on all matured labels** with the selected epoch count / penalty; audited in `timing_audit.csv` |
| 8 | Win rate vs 0 and turnover inflated by build/liquidation | — | Win rate = weeks beating cash; turnover = weekly rebalancing only (all trades still charged) |
| 9 | Feature names implied daily windows | `rsi_14`, `dist_ma_50` on weekly bars | Renamed `rsi_14w`, `dist_ma_50w`, … (same values) |
| 10 | CI workflow pushed to `main` from any branch | `git push origin HEAD:main` | Pushes to the branch that triggered the run |"""

    attribution_md = ""
    if attribution is not None:
        tbl = attribution.pivot_table(index="model", columns=["signals", "portfolio"], values="Sharpe")
        tbl = tbl.reindex(["ml_ensemble", "mlp_ens", primary])
        tbl.index = [_label(i) for i in tbl.index]
        cols = list(tbl.columns)
        tbl.columns = [f"{s} signals / {pf.split(' ', 1)[0]} portfolio" for s, pf in cols]
        get = lambda s, pf: tbl[f"{s} signals / {pf} portfolio"]
        port_effect = (get("v1", "v2") - get("v1", "v1")).mean() / 2 + (get("v2", "v2") - get("v2", "v1")).mean() / 2
        sig_effect = (get("v2", "v1") - get("v1", "v1")).mean() / 2 + (get("v2", "v2") - get("v1", "v2")).mean() / 2
        attribution_md = f"""## Attribution: signals versus portfolio construction

Each cell re-trades one set of saved scores through one portfolio rule; everything else is identical.
"v1 signals" are the scores from the original run (`results/v1_original_spec`); for the ML and MLP
rows the v1 scores are the single-seed v1 versions of those models.

{tbl.round(3).to_markdown()}

![Attribution](attribution.png)

Reading across a row isolates the portfolio change; reading down a portfolio column isolates the
signal-training change. Averaged over the three models, switching from v1's uncalibrated alpha to the
IC-scaled alpha changes net Sharpe by **{port_effect:+.3f}**, and switching from v1 to v2 signal training
changes it by **{sig_effect:+.3f}**. The calibrated portfolio is the methodologically sound rule (it lets the
risk model act and does not assume a 150%/yr edge), but on this test period it did not pay: tilting a
minimum-variance core towards weak signals added turnover and 2020 losses. That is a finding about the
signals, not a reason to switch back to the uncalibrated rule after seeing the test period.
"""
    alpha_md = ""
    if alpha is not None:
        t = alpha[["alpha_ic", "strategy", "CAGR", "Sharpe", "Avg Turnover", "Names Held",
                   "Interior Weights", "MinVar Overlap"]].copy()
        t["strategy"] = t.strategy.map(_label)
        alpha_md = f"""### Alpha-scaling sensitivity (same v2 signals)

{t.round(4).to_markdown(index=False)}

![Alpha scaling](alpha_scaling.png)

A long-only optimizer with a 2% cap lands on "corner" solutions at every scaling (about 50 names at
the cap, few weights in between), so the number of names barely moves. What changes is *who decides
which names*: with v1's uncalibrated scaling the score ranking alone picks them and the covariance
matrix is ignored (low overlap with the minimum-variance holdings); as the IC prior shrinks, the risk
model takes over and holdings converge towards minimum variance. The IC prior of {config['alpha_ic']} was fixed before the v2 run; the other values are a
sensitivity check, not a menu to choose from after the fact.
"""
    robust_md = ""
    if robust is not None:
        rows = [r for r in ["ml_ensemble", "mlp_ens", primary, "gru_ml_blend", "equal_weight",
                            "min_variance", "market_benchmark"] if r in robust.index]
        extra = ""
        if robust_sig is not None:
            rs = robust_sig[robust_sig.strategy == primary]
            ra = rs[rs.family.str.startswith("A")]
            if len(ra):
                extra = (f" In that universe the primary GRU's mean-return difference versus the ML "
                         f"baseline is {ra.annual_mean_difference.iloc[0]:+.2%} "
                         f"(Holm p = {ra.holm_p_value.iloc[0]:.3f}).")
        robust_md = f"""## Robustness: dollar-volume universe

The primary universe ranks 2013 **share** volume, which favours low-priced, high-share-count names
(BAC, F, GE, PFE, C, T). This run re-ranks by 2013 average **dollar** volume (split-adjusted price ×
split-adjusted volume), closer to "largest companies", and repeats the entire pipeline unchanged.{extra}

{_fmt_perf(robust, rows)}
"""
    v1_md = ""
    if v1 is not None:
        rows = [r for r in ["ml_ensemble", "mlp", "gru_12w_seed42", "gru_ml_blend", "market_benchmark"]
                if r in v1.index]
        d = v1.loc[rows, ["CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]].copy()
        for c in ("CAGR", "Max Drawdown", "Avg Turnover"):
            d[c] = d[c].map(_pct)
        d["Sharpe"] = d.Sharpe.map(lambda x: f"{x:.3f}")
        if v1_signal is not None:
            d["mean rank IC"] = v1_signal.reindex(rows).mean_rank_ic.map(
                lambda x: "" if pd.isna(x) else f"{x:.4f}")
        v1_md = f"""## v1 reference run (original specification, same machine)

Re-running the unchanged v1 code reproduced the committed v1 numbers (neural models exactly; the ML
baseline within 0.002 Sharpe). Turnover here is v1's definition, including the initial build and
final liquidation.

{d.to_markdown()}
"""
    nn_log = log[log.model.str.startswith(("gru", "mlp"))]
    en_log = log[log.model == "ml_ensemble"]
    focus_rows = ["ml_ensemble", "mlp_ens", primary, "gru_ml_blend", "equal_weight", "min_variance",
                  "market_benchmark"]
    other_rows = [r for r in perf.index if r not in focus_rows]
    caution = ("**SMOKE TEST ONLY — these short-run results are not the final experiment.**\n\n"
               if info["smoke_test"] else "")
    sig_show = sig[["family", "strategy", "baseline", "annual_mean_difference", "mean_ci_low",
                    "mean_ci_high", "sharpe_difference", "sharpe_ci_low", "sharpe_ci_high",
                    "tracking_error", "mean_p_value", "holm_p_value"]].copy()
    sig_show["strategy"] = sig_show.strategy.map(_label)
    sig_show["baseline"] = sig_show.baseline.map(_label)
    sig_md = sig_show.round(4).to_markdown(index=False)
    signal_show = signal.copy()
    signal_show.index = [_label(i) if i in LABELS else i for i in signal_show.index]
    cost_show = costs[["strategy", "cost_bps", "CAGR", "Sharpe"]].copy()
    cost_show["strategy"] = cost_show.strategy.map(_label)
    sub_show = subperiods[["strategy", "period", "CAGR", "Sharpe", "Max Drawdown"]].copy()
    sub_show["strategy"] = sub_show.strategy.map(_label)

    report = f"""# MTH9889: Does temporal information improve systematic equity allocation? (v2)

{caution}## Summary

{chr(10).join(headline)}

The test covers **{info['test_weeks']} weekly holding periods** from execution on **{info['first_execution']}**
to liquidation on **{info['last_exit']}**, with **{info['refits']} walk-forward refits**. All results are
after 10 bps per unit of traded notional. A two-year, crisis-heavy sample cannot establish a persistent
edge: treat every point estimate together with its interval.

## What changed from v1 and why

v1 (the `main` branch) was a careful leakage-aware pipeline, but a review of its outputs found that
several design choices kept the experiment from separating the models. v2 keeps the data, universe,
features, label, timing rules, risk model, constraints and costs, and changes only the items below.

{changes}

**Caveat on the v1 → v2 comparison.** The v2 changes were designed after the v1 test-period results were
known, so v1 versus v2 is *not* a clean out-of-sample comparison. Two safeguards limit this: every v2 change
targets a mechanism visible in v1 diagnostics (saturated weights, constant predictions, flat validation
loss), not a performance number; and the v2 code and configuration (including the IC prior, ensembles and
primary model) were committed before the v2 experiment was run, then run once.

## Data, universe and timing (unchanged from v1)

- Course data: adjusted prices and volume, static sectors, daily Fama–French five factors.
- Universe: top 100 names by **2013** average share volume (180+ observations), frozen; all evaluation is
  2018-11 to 2020-11. The supplied list is today's constituents, so **survivorship bias remains**.
- Signal Friday close → trade at the next trading day's close → hold one week.
- Target: next holding-period return minus RF and signal-time FF5 betas × realized factor returns,
  z-scored within date. A label enters training only after its exit date has passed.
- 21 features (momentum 4/12/26/52w, reversal 1/2w, volatility 4/12/26w, vol ratio, autocorrelation,
  RSI 14w, Bollinger 20w, MACD, MA distance 10/50w, FF5 betas), z-scored within date.

## Models and training (v2)

- **ML baseline:** ElasticNet (penalty by validation IC) + random forest (64 trees, depth 6) + XGBoost
  (80 trees, depth 3), averaged as standardized scores.
- **MLP control:** 21 current features → 16 ReLU units → 1, three seeds, averaged.
- **GRU (primary):** 12 weekly feature vectors → 16-unit GRU → dropout 0.1 → linear; three seeds
  (42 / 7 / 2026), averaged. Window ablation at 4 and 26 weeks (seed 42).
- **Loss:** negative mean within-date Pearson correlation (an IC loss), on minibatches of
  {config['dates_per_batch']} whole signal dates. Only within-date ranking reaches the portfolio, so level
  and scale errors that dominate pooled MSE are irrelevant.
- **Validation:** latest {config['train_weeks']} matured weeks; the last {config['validation_weeks']}
  validate with a purge gap; AdamW (lr {config['learning_rate']}, wd {config['weight_decay']}), clip 1,
  ≤ {config['max_epochs']} epochs, patience {config['patience']} on validation IC.
- **Final fit:** each model is refit on all matured labels using the selected epoch count / penalty,
  then frozen for {config['refit_weeks']} weeks.

Validation IC across refits (neural nets): median {nn_log.validation_ic.median():.4f}, range
{nn_log.validation_ic.min():.4f} to {nn_log.validation_ic.max():.4f}; selected epochs range
{int(nn_log.best_epoch.min())}–{int(nn_log.best_epoch.max())}. ElasticNet penalties chosen:
{', '.join(str(x) for x in en_log.elasticnet_alpha)} (all with non-zero coefficients).

![Learning curve](learning_curve.png)

## Portfolio construction and benchmarks

One convex problem for every signal: maximize α'w − ({config['risk_aversion']}/2)·w'Σw −
{config['l2_penalty']}·‖w‖², long-only, fully invested, ≤ {config['max_weight']:.0%} per stock and
≤ {config['sector_cap']:.0%} per sector. Σ is Ledoit–Wolf on the latest 52 weekly returns, annualized.
α = IC × σ × z × 52 with IC = {config['alpha_ic']}, σ the median cross-sectional weekly residual volatility of
the training window and z the clipped (±3) within-date score. Benchmarks use the same dates, caps and costs:
**equal weight** (1/N) and **minimum variance** (the same optimizer with α = 0). Turnover is measured against
drifted weights; initial and final trades are charged.

## Out-of-sample performance

{_fmt_perf(perf, focus_rows)}

Robustness variants (single seeds, window ablation):

{_fmt_perf(perf, other_rows)}

Sharpe uses weekly excess returns × √52. Win rate is the share of weeks beating cash. Avg turnover is weekly
rebalancing turnover (initial build and terminal sale excluded from the average but charged in returns).
Names held counts positions above zero; MinVar overlap is the average weekly Σ min(wᵢ, wᵢᴹⱽ) with the
zero-alpha minimum-variance portfolio (100% = identical holdings).

![Equity and drawdown](equity_drawdown.png)

![Relative to equal weight](relative_to_equal_weight.png)

## Prediction quality

{signal_show.round(4).to_markdown()}

Rank IC is the within-date Spearman correlation between score and the realized factor-adjusted label. With
~100 stocks per date, a single week's IC has a standard error of about 0.10, so only the t-statistic across
weeks is informative.

![Ablations](ablations.png)

{attribution_md}
{alpha_md}
## Statistical comparison

Paired circular block bootstrap ({config['bootstrap_samples']} replicates, {config['bootstrap_block_weeks']}-week
blocks) on weekly net returns. Holm adjustment within each pre-specified family: **A** compares the MLP, the
primary GRU and the blend against the ML baseline; **B** asks whether each signal beats its own zero-alpha
(minimum-variance) portfolio. Sharpe intervals are descriptive.

{sig_md}

Tracking error between strategies sharing one optimizer and universe is small, so with 107 weeks even
economically meaningful differences (1–3% a year) cannot be distinguished from noise.

## Costs and subperiods

{cost_show.round(4).to_markdown(index=False)}

{sub_show.round(4).to_markdown(index=False)}

{robust_md}
{v1_md}
## Interpretation and limitations

- **The universe dominates.** Holding a constrained, diversified slice of a 2013 share-volume universe trailed
  the cap-weighted market over 2018–2020 regardless of the signal. Compare models with the equal-weight and
  minimum-variance portfolios, not with the market.
- **Signals are weak.** Mean rank ICs of a few hundredths are typical for weekly residual returns from price
  features; nothing here survives a multiple-testing adjustment at conventional levels unless stated above.
- **Recurrence is not shown to matter.** Compare the 3-seed GRU against the 3-seed MLP (same loss, data and
  ensembling) and the 4/12/26-week windows; similar results mean the hand-built features already summarize
  most of the history the GRU sees.
- **Remaining limitations:** survivorship bias in the supplied constituent list, static sectors, a single short
  evaluation era containing the 2020 shock, and no market-impact model.

## Reproducibility and provenance

`python scripts/fetch_data.py`, `python -m pytest -q`, `python scripts/run_experiment.py`, then
`python scripts/run_experiment.py --universe dollar_volume --output results/robustness_dollar_volume` and
`python scripts/render_report.py`. The v1 reference scores live in `results/v1_original_spec`. Configuration is
in `config.json`, refit boundaries in `timing_audit.csv`, package versions in `environment.txt`. Seeds are fixed;
BLAS/hardware differences can still move results slightly.

Course assignment and original notebook: Oualid Missaoui, *Deep Learning in Finance, Baruch MFE*, repository
`omroot/DLinFinance-BaruchMFE2026`, snapshot `5e769a452bd9e9b09a8d38986d250093e8643e81`. v1 and v2 were
prepared with AI assistance; disclose assistance according to course rules.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    _chinese_summary(output, info, perf, a, b, primary, v1, attribution)
    create_notebook(root, output, info)


def _chinese_summary(output, info, perf, a, b, primary, v1, attribution):
    p, ml, mlp, ew, mv, mkt = (perf.loc[k] for k in (primary, "ml_ensemble", "mlp_ens", "equal_weight",
                                                       "min_variance", "market_benchmark"))
    v1_line = (f"- v1 main model (single-seed 12-week GRU, uncalibrated alpha) has a Sharpe of {v1.loc['gru_12w_seed42', 'Sharpe']:.3f}.\n"
               if v1 is not None else "")
    text = f"""# MTH9889 project results at a glance (v2)

Question: can temporal information improve a systematic equity strategy? GRU alpha predictions compared with traditional models.

- Formal evaluation: {info['first_execution']} to {info['last_exit']}, {info['test_weeks']} weeks, {info['refits']} walk-forward refits.
- Main model (12-week GRU averaged over 3 seeds): Sharpe {p.Sharpe:.3f}, CAGR {p.CAGR:.2%}, max drawdown {p['Max Drawdown']:.2%}.
- ML baseline: Sharpe {ml.Sharpe:.3f}; MLP (3 seeds): Sharpe {mlp.Sharpe:.3f}.
- Equal-weight portfolio: Sharpe {ew.Sharpe:.3f}; minimum variance (no alpha): Sharpe {mv.Sharpe:.3f}; market: Sharpe {mkt.Sharpe:.3f}.
- Annualized mean return difference of the GRU versus ML: {a.loc[primary, 'annual_mean_difference']:+.2%}, Holm-adjusted p = {a.loc[primary, 'holm_p_value']:.3f}.
- Annualized mean return difference of the GRU versus its minimum-variance portfolio: {b.loc[primary, 'annual_mean_difference']:+.2%}, Holm-adjusted p = {b.loc[primary, 'holm_p_value']:.3f}.
{v1_line}
## Main changes in v2

1. Alpha is calibrated as Grinold-Kahn (IC x residual volatility x z-score, with an IC prior of 0.05). In v1 a one-standard-deviation score meant about 150% a year of alpha, so the optimizer degenerated into "the top 50 stocks at 2% each" and the risk model barely mattered.
2. Equal-weight (1/N) and minimum-variance (zero alpha) benchmarks are added, with the same constraints, dates and costs as the models.
3. ElasticNet chooses its penalty by validation IC, so all-zero coefficients no longer occur; the ML ensemble averages standardized scores; undefined (NaN) IC values are no longer counted as negative.
4. Neural networks use a per-date correlation (IC) loss and stop early on validation IC; the main model averages 3 seeds; after the epoch count is chosen the model is retrained on all mature labels.
5. Win rate is now "the share of weeks beating the risk-free rate"; turnover counts only the weekly rebalancing (all costs are still charged).

Note: the v2 changes were designed after seeing the v1 test-period results, so the v1 versus v2 comparison is not a strict out-of-sample test. The v2 code and parameters were committed before the run, and the run was done once.

Limitations: the stock list has survivorship bias, the sectors are a static classification, and the short test period includes the 2020 shock. The results are not a promise of tradable returns.
"""
    (output / "SUMMARY.md").write_text(text, encoding="utf-8")


def create_notebook(root, output, info):
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    rel = output.relative_to(root).as_posix()
    nb.cells = [
        md("# MTH9889 — Deep Learning Enhanced Systematic Equity Strategy (v2)\n\n"
           "**GRU alpha forecasting with an IC loss, seed ensembles, calibrated portfolio alphas and "
           "naive benchmarks, under leakage-aware walk-forward evaluation.**\n\n"
           "The pipeline lives in `src/equity/`; this notebook shows the key code and the saved results of "
           "the full run. Set `RUN_TRAINING = True` to rerun everything (about 10 minutes on a laptop CPU)."),
        code("from pathlib import Path\nimport sys, json, inspect\nimport pandas as pd\n"
             "from IPython.display import display, Markdown, Image\n"
             "ROOT = Path.cwd()\nif not (ROOT / 'src').exists(): ROOT = ROOT.parent\n"
             "sys.path.insert(0, str(ROOT / 'src'))\n"
             f"OUT = ROOT / '{rel}'\n"
             "from equity.config import Config\nfrom equity.experiment import run\n"
             "RUN_TRAINING = False  # True reruns data preparation, training, and portfolios\n"
             "if RUN_TRAINING:\n    OUT = run(ROOT)\n"
             "display(pd.Series(json.loads((OUT / 'config.json').read_text()), name='Configuration'))"),
        md("## Data and formation-period universe\n\n"
           "`scripts/fetch_data.py` retrieves the pinned course snapshot and verifies checksums. The 100-name "
           "universe uses 2013 data only. Survivorship bias and static sectors remain limitations."),
        code("display(pd.read_csv(OUT / 'universe.csv').head(15))\n"
             "display(pd.Series(json.loads((OUT / 'diagnostics.json').read_text()), name='Run audit'))"),
        md("## Deep learning model and IC loss\n\n"
           "A 16-unit GRU reads 12 weekly vectors of 21 cross-sectionally standardized features. It is trained "
           "on whole signal dates with a within-date correlation loss, because the portfolio only uses each "
           "model's ranking within a date."),
        code("from equity.models import AlphaNet, within_date_correlation, fit_neural\n"
             "print(AlphaNet(21, 16, 'gru'))\n"
             "print(inspect.getsource(AlphaNet))\nprint(inspect.getsource(within_date_correlation))"),
        md("## Leakage audit\n\nEvery label used for training, validation or the final refit matured before "
           "the refit date."),
        code("audit = pd.read_csv(OUT / 'timing_audit.csv')\n"
             "for col, limit in [('train_latest_label_exit', 'validation_first_signal'),\n"
             "                   ('validation_latest_label_exit', 'refit_date'),\n"
             "                   ('final_fit_latest_label_exit', 'refit_date')]:\n"
             "    assert (pd.to_datetime(audit[col]) <= pd.to_datetime(audit[limit])).all(), col\n"
             "display(audit)\ndisplay(Image(filename=str(OUT / 'learning_curve.png')))"),
        md("## Calibrated portfolio alphas\n\nv1 passed z × σ × 52 to the optimizer (≈150%/yr for a 1σ "
           "score), which saturated the 2% caps. v2 multiplies by an IC prior (Grinold–Kahn)."),
        code("from equity.portfolio import expected_alpha, optimize\nprint(inspect.getsource(expected_alpha))"),
        md("## Out-of-sample performance with naive benchmarks"),
        code("display(pd.read_csv(OUT / 'performance.csv').set_index('strategy').round(4))\n"
             "display(Image(filename=str(OUT / 'equity_drawdown.png')))\n"
             "display(Image(filename=str(OUT / 'relative_to_equal_weight.png')))"),
        md("## Prediction quality, ablations, and attribution"),
        code("display(pd.read_csv(OUT / 'signal_metrics.csv').round(4))\n"
             "display(Image(filename=str(OUT / 'ablations.png')))\n"
             "for name in ['attribution', 'alpha_scaling']:\n"
             "    if (OUT / f'{name}.png').exists():\n"
             "        display(Image(filename=str(OUT / f'{name}.png')))\n"
             "display(pd.read_csv(OUT / 'cost_sensitivity.csv').round(4))\n"
             "display(pd.read_csv(OUT / 'subperiods.csv').round(4))"),
        md("## Statistical uncertainty\n\nPaired block bootstrap; Holm adjustment within family A "
           "(models vs ML baseline) and family B (each signal vs its zero-alpha portfolio)."),
        code("display(pd.read_csv(OUT / 'significance.csv').round(4))"),
        md("## Full analysis report"),
        code("display(Markdown((OUT / 'REPORT.md').read_text(encoding='utf-8')))")
    ]
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    target = root / "notebooks" / ("smoke_strategy.ipynb" if info['smoke_test'] else "systematic_equity_strategy_enhanced.ipynb")
    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(root)}})
    client.execute()
    nbf.write(nb, target)
    print(f"Executed notebook saved: {target}", flush=True)
