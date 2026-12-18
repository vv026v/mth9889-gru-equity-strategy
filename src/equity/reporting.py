"""Generate an evidence-based report, plots, and an executed submission notebook."""
from pathlib import Path
import json
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from nbclient import NotebookClient


def generate_report(root, output):
    config = json.loads((output / "config.json").read_text())
    info = json.loads((output / "diagnostics.json").read_text())
    perf = pd.read_csv(output / "performance.csv", index_col=0)
    sig = pd.read_csv(output / "significance.csv").set_index("strategy")
    signal = pd.read_csv(output / "signal_metrics.csv", index_col=0)
    bt = pd.read_csv(output / "backtest.csv", parse_dates=["signal_date", "entry_date", "exit_date"])
    primary = info["primary_model"]
    focus = ["ml_ensemble", "mlp", primary, "gru_ml_blend", "market_benchmark"]
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for name in focus:
        g = bt[bt.strategy == name]
        wealth = np.r_[1, np.cumprod(1 + g["return"].to_numpy())]
        dates = pd.DatetimeIndex([g.entry_date.iloc[0]] + list(g.exit_date))
        axes[0].plot(dates, wealth, label=name)
        axes[1].plot(dates, wealth / np.maximum.accumulate(wealth) - 1, label=name)
    axes[0].set(title="Out-of-sample equity after trading costs", ylabel="Wealth (initial = 1)")
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].set(title="Drawdown includes initial capital", ylabel="Drawdown")
    for ax in axes: ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output / "equity_drawdown.png"); plt.close(fig)
    ablations = ["ml_ensemble", "mlp"] + [s for s in perf.index if "gru_" in s and "seed" in s]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    perf.loc[ablations, "Sharpe"].plot.bar(ax=axes[0], color="#2563eb")
    signal.reindex(ablations).mean_rank_ic.plot.bar(ax=axes[1], color="#0d9488")
    axes[0].set_title("Window and seed sensitivity: net Sharpe")
    axes[1].set_title("Prediction quality: mean rank IC")
    for ax in axes:
        ax.axhline(0, color="black", lw=.6); ax.tick_params(axis="x", rotation=65)
    fig.tight_layout(); fig.savefig(output / "ablations.png"); plt.close(fig)
    learning = pd.read_csv(output / "learning_curves.csv")
    first = learning.refit_date.iloc[0]
    g = learning[(learning.refit_date == first) & (learning.model == primary)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(g.epoch, g.train_mse, label="Training")
    ax.plot(g.epoch, g.validation_mse, label="Chronological validation")
    ax.set(title=f"Primary GRU learning curve: first refit {first}", xlabel="Epoch", ylabel="MSE")
    ax.legend(); fig.tight_layout(); fig.savefig(output / "learning_curve.png"); plt.close(fig)
    s = sig.loc[primary]
    improved = perf.loc[primary, "Sharpe"] > perf.loc["ml_ensemble", "Sharpe"]
    claim = "higher" if improved else "lower"
    conclusion = ("The primary GRU has a " + claim + " realized net Sharpe than the corrected ML baseline. ")
    if s.holm_p_value < .05 and s.annual_mean_difference > 0:
        conclusion += "The paired block test rejects equal mean returns after Holm adjustment for the three planned comparisons."
    else:
        conclusion += "The experiment does not establish a statistically significant positive mean-return improvement after the planned multiple-comparison adjustment."
    display = perf[["CAGR", "Sharpe", "Sortino", "Max Drawdown", "Calmar", "Win Rate", "Avg Turnover"]].copy()
    for col in ("CAGR", "Max Drawdown", "Win Rate", "Avg Turnover"):
        display[col] = display[col].map(lambda x: f"{x:.2%}")
    for col in ("Sharpe", "Sortino", "Calmar"):
        display[col] = display[col].map(lambda x: f"{x:.3f}")
    seed_names = [name for name in perf.index if name.startswith(f"gru_{config['primary_sequence']}w_seed")]
    seed_sharpes = perf.loc[seed_names, "Sharpe"]
    costs = pd.read_csv(output / "cost_sensitivity.csv")
    subperiods = pd.read_csv(output / "subperiods.csv")
    window_text = ", ".join(f"{k} weeks: {perf.loc[f'gru_{k}w_seed42','Sharpe']:.3f}"
                            for k in config['sequence_lengths'])
    interpretation = f"""### What these comparisons actually show

- **Nonlinearity versus temporal information.** The MLP's net Sharpe is {perf.loc['mlp','Sharpe']:.3f}, versus {perf.loc[primary,'Sharpe']:.3f} for the primary GRU. A GRU–ML difference alone cannot establish that recurrence is responsible: the simpler current-feature neural control is an essential comparison.
- **Window length.** Net Sharpe across the fixed-seed window study is {window_text}. These point estimates do not justify selecting the best window after seeing the test period; the primary 12-week choice remains fixed.
- **Initialization variability.** Across the specified 12-week GRU seeds, net Sharpe ranges from {seed_sharpes.min():.3f} to {seed_sharpes.max():.3f}, compared with the ML baseline's {perf.loc['ml_ensemble','Sharpe']:.3f}. The seed study should be read as sensitivity, not independent replications of market history.
- **Prediction versus implementation.** Primary GRU mean rank IC is {signal.loc[primary,'mean_rank_ic']:.4f}, compared with ML's {signal.loc['ml_ensemble','mean_rank_ic']:.4f}; average full-L1 turnover is {perf.loc[primary,'Avg Turnover']:.2%} versus {perf.loc['ml_ensemble','Avg Turnover']:.2%}. The experiment changes both ranking and resulting turnover, so their contributions to net performance are not causally isolated.
- **Blending is not automatically beneficial.** The fixed blend's net Sharpe is {perf.loc['gru_ml_blend','Sharpe']:.3f}. Its score weights were not optimized on the test set. An improved IC does not guarantee a higher constrained portfolio Sharpe.

Cost sensitivity (fixed predictions and target weights):

{costs[['strategy','cost_bps','CAGR','Sharpe']].round(4).to_markdown(index=False)}

Subperiod evidence, with the split set at the start of 2020 rather than a hindsight-selected market turning point:

{subperiods[['strategy','period','CAGR','Sharpe','Max Drawdown']].round(4).to_markdown(index=False)}

These tables describe where differences arise; they do not prove a stable regime-dependent edge. In particular, a pattern concentrated in 2020 needs independent validation outside this short crisis-heavy period.
"""
    caution = "**SMOKE TEST ONLY — these short-run results are not the final experiment.**\n\n" if info["smoke_test"] else ""
    report = f"""# MTH9889: Does temporal information improve systematic equity allocation?

{caution}## Research question and result

We compare a small GRU alpha model with an ElasticNet / random-forest / XGBoost ensemble, an MLP control, and a fixed 50/50 GRU–ML score blend. The primary model is specified in advance as `{primary}`; window and seed variations are robustness analyses, not a test-set model-selection procedure.

{conclusion}

The evaluated period contains **{info['test_weeks']} nonoverlapping weekly holding intervals**, from execution on **{info['first_execution']}** to liquidation on **{info['last_exit']}**. There are **{info['refits']} walk-forward refits**. The baseline net Sharpe is **{perf.loc['ml_ensemble','Sharpe']:.3f}**, versus **{perf.loc[primary,'Sharpe']:.3f}** for the primary GRU and **{perf.loc['gru_ml_blend','Sharpe']:.3f}** for the blend. These are observations from this supplied dataset, not evidence of future profitability.

## Data and investable universe

The course provides adjusted stock prices, share volume, static sector labels, and daily Fama–French five factors. Select the top 100 names by average share volume during **2013-01-01 through 2013-12-31**, requiring 180 observed formation-period prices. Freeze that universe before both fitting and evaluation. Do not select names by future coverage or use full-period volume. The exact ranking is in `universe.csv`.

The supplied 504-name universe is not a historical constituent/delisting database. Fixing the selection date removes future-volume selection but **does not remove source survivorship bias**. Sector labels and adjusted-price vintage are also supplied snapshots. Results are conditional on this dataset, not a survivorship-free S&P 500 replication. The formation year is an ex-ante design choice, not tuned on backtest performance.

## Signal, target, and execution timing

Features use information through Friday close. Orders execute at the close of the next available trading day, usually Monday; positions are held until the corresponding close one week later. Stock returns and FF factors are measured over that exact interval. A target is usable for training only after its exit date has passed. The strategy therefore never assumes it can trade at the same closing price that generated its signal.

At signal time t, estimate each stock's five factor betas using the latest 52 weekly observations. Define the target as the subsequent holding-period stock return minus the matched risk-free return and the five realized factor returns multiplied by those **signal-time** betas. Cross-sectionally standardize that realized residual. This is a realized factor-adjusted return proxy, not a directly tradable pure-alpha return. Daily factor legs are compounded using the same convention as the course baseline; compounding daily long-short factor returns is an approximation to an exactly rebalanced multi-day factor decomposition.

The original notebook shifted a rolling historical regression intercept by one week. Because that intercept can already be computed from information available at the signal date, it is not the same forecasting problem. We correct the label for **every** model and do not claim direct comparability with the original notebook's printed results.

## Features, models, and validation

All models use the same 21 features: four momentum horizons, two reversal measures, three volatility horizons, volatility ratio, lagged-return autocorrelation, RSI, Bollinger position, normalized MACD, two moving-average distances, and five FF betas. Each feature is standardized across stocks on the same signal date and clipped to ±5. Missing values are never backward-filled; stock/date eligibility requires a complete longest-lookback sequence, common to all model comparisons.

The ML baseline averages three regressors. ElasticNet selects alpha from 0.001 / 0.01 / 0.1 using chronological validation; random forest uses 64 trees, depth 6 and minimum leaf 30; XGBoost uses 80 trees, depth 3, learning rate 0.05 and L2 regularization 5. These are controlled baseline model families, not a literal replay of all original hyperparameters.

The MLP uses the current 21 features and one 16-unit ReLU layer. The GRU uses one recurrent layer with 16 hidden units and a dropout-0.1 linear output head. It minimizes MSE on standardized residual targets, with AdamW (learning rate 0.001, weight decay 0.001), gradient clipping at 1, batches of 512, at most {config['max_epochs']} epochs, and validation early stopping (patience {config['patience']}). There is no state carried between different stocks or overlapping samples. Both architectures have a linear scalar output; the MLP is a simple nonlinear control, not a parameter-count-matched proof of temporal causality.

Refit every {config['refit_weeks']} weeks. Each refit uses the latest {config['train_weeks']} matured weekly labels, with the last {config['validation_weeks']} dates reserved for validation. Purge training labels that mature after the first validation signal. All models fit on the same earlier training rows; validation rows are used for tuning/early stopping, not model fitting. Between refits, weights are frozen while new signal-time features are evaluated. `timing_audit.csv` records all boundaries and maturity dates. The late-2018 to 2020 evaluation is out of sample for each fit, but includes adaptive use of earlier matured test-period observations in later walk-forward fits, as a live updating strategy would.

## Risk model, portfolio, and costs

All models share the same Ledoit–Wolf covariance estimator on the latest 52 weekly returns, annualized by 52. An alpha score is a ranking signal; it is not passed to the optimizer as a raw return. Instead, cross-sectionally standardize and clip scores to ±3 and multiply by a historical training-only residual scale, then annualize by 52. This is a fixed heuristic calibration, not an unbiased expected-return estimator.

Solve one consistent convex mean–variance objective: expected alpha minus 5/2 times annual variance minus 0.1 times squared weights. Enforce full investment, long-only positions, at most 2% per stock and 25% per sector. We use CVXPY directly rather than the baseline's PyPortfolioOpt wrapper. Holding one optimization objective fixed isolates the signal-model comparison; it does not reproduce all original optimizer variants.

Rebalance weekly. Compute turnover against **drifted pre-trade weights across the full universe**, including sold-out holdings. Deduct 10 basis points per unit of absolute traded notional, including initial purchases and terminal liquidation. This is the full L1 turnover convention, not half turnover. Costs reduce capital before the next return is applied. No leverage, borrowing, market-impact model, or changing spread is assumed. Missing returns on held names cause an error rather than being silently replaced by zero. The FF market benchmark uses identical holding dates, without transaction costs; it is a contextual benchmark rather than a constrained 100-stock comparator.

## Out-of-sample performance

{display.to_markdown()}

![Equity and drawdown](equity_drawdown.png)

CAGR includes the first holding period. Drawdown starts from initial wealth 1. Sharpe uses matched weekly excess returns; Sortino uses the root mean square of negative excess returns across **all** periods. Annualization uses 52 weeks. Turnover includes initial and final trades. Small samples, changing regimes, and serial dependence limit precision.

## Prediction quality and ablations

{signal.round(4).to_markdown()}

Rank IC is the within-date Spearman correlation of scores and realized factor-adjusted labels. MSE is informative for trained target predictions, but the blend is a standardized score combination, so its MSE is not directly comparable as a calibrated prediction. Positive IC need not improve long-only portfolio performance after risk constraints and trading costs.

![Window and seed sensitivity](ablations.png)

The 4/12/26-week comparison uses the same eligible stocks/dates and training targets. The three seeds at 12 weeks measure optimization variability, not uncertainty from sampling new market histories. Review `subperiods.csv` for pre-2020 versus 2020 behavior and `cost_sensitivity.csv` for 0/10/25/50-bps cost scenarios with unchanged predictions/weights. These exploratory comparisons are not used to choose a winning configuration after viewing the test period.

{interpretation}

![First-fit learning curve](learning_curve.png)

The training/validation gap and selected epochs across refits are recorded in `learning_curves.csv` and `training_log.csv`. Validation stopping, small hidden width, dropout, weight decay, clipping, pooled stock training, and restricted model choices mitigate overfitting; none guarantees generalization. Overlapping sequences and correlated stocks mean the row count overstates independent information.

## Statistical comparison

{sig.round(5).to_markdown()}

Use a paired circular block bootstrap with {config['bootstrap_samples']} replicates and {config['bootstrap_block_weeks']}-week blocks. Resample the same dates for candidate, baseline and risk-free returns. Report percentile intervals for annualized mean-return and Sharpe differences. The two-sided mean-return p-value uses centered differences under the null. Apply Holm adjustment to the three planned comparisons (MLP, primary GRU, blend) against ML. The Sharpe interval is descriptive; it is not a separate multiple-testing-adjusted significance test. Short, crisis-heavy samples and the chosen block length limit inference; bootstrap results are not proof of a stable edge.

## Interpretation and limitations

{conclusion} Plausible explanations for weak or unstable gains include low residual-return signal-to-noise, limited independent time observations, regime change during 2020, redundancy of lag information already summarized by momentum/volatility features, and constraints that compress differences in target weights. These are hypotheses consistent with the design, not causal findings.

The primary result should be interpreted alongside the MLP, window/seed variability, IC, costs and subperiods. A stronger architecture is not automatically a better trading strategy. Do not select the best reported seed or window as a validated winner. The project has a single short evaluation era; a longer untouched historical constituent dataset and an external replication would be needed for stronger claims.

## Reproducibility and provenance

Run `python scripts/fetch_data.py`, `python -m pytest -q`, then `python scripts/run_experiment.py`. Set `RUN_TRAINING=True` in the enhanced notebook to run the same pipeline interactively. The default notebook loads the saved experiment and displays its evidence. Full source is in `src/equity/`, exact configuration in `config.json`, data checksums in `data_manifest.json`, and installed versions in `environment.txt`. Seeds are fixed; hardware/library differences can still alter numerical paths.

The course assignment and original notebook are attributed to Oualid Missaoui, *Deep Learning in Finance, Baruch MFE Fall 2026*, repository `omroot/DLinFinance-BaruchMFE2026`, snapshot `5e769a452bd9e9b09a8d38986d250093e8643e81`. Original materials remain separately identified. This implementation and analysis were prepared with AI assistance; the student should verify, understand, and disclose assistance according to course rules. No claim of independent manual authorship is made.
"""
    (output / "REPORT.md").write_text(report)
    chinese = f"""# MTH9889 项目结果速读

题目：时序信息能否改善系统化股票策略？基于 GRU 的 alpha 预测与传统模型集成。

- 正式评估：{info['first_execution']} 至 {info['last_exit']}，共 {info['test_weeks']} 周。
- 原模型家族的修正版 ML 基线：Sharpe {perf.loc['ml_ensemble','Sharpe']:.3f}，CAGR {perf.loc['ml_ensemble','CAGR']:.2%}。
- 预先指定的 12 周 GRU：Sharpe {perf.loc[primary,'Sharpe']:.3f}，CAGR {perf.loc[primary,'CAGR']:.2%}。
- 固定 50/50 集成：Sharpe {perf.loc['gru_ml_blend','Sharpe']:.3f}，CAGR {perf.loc['gru_ml_blend','CAGR']:.2%}。
- GRU 相对 ML 的平均收益差检验，Holm 校正后 p 值：{s.holm_p_value:.4f}。

主 GRU 的 Sharpe 点估计{'高于' if improved else '低于'}基线。MLP 的 Sharpe 为 {perf.loc['mlp','Sharpe']:.3f}；GRU 指定种子的 Sharpe 范围为 {seed_sharpes.min():.3f}–{seed_sharpes.max():.3f}。是否存在显著的正收益提升，需要结合上面的校正后 p 值和报告中的置信区间判断，不能把单次点估计解读成“时序深度模型稳定优于传统方法”。

只报告实际结果，不以跑赢基线为前提。详见英文 REPORT.md 中的显著性、窗口和随机种子对照。

主要修正：用已实现的持有期因子调整后收益作标签；周五信号、下一交易日收盘成交；只用已成熟标签；收益率协方差按周频正确年化；使用漂移后权重计算全股票池换手；包括首期收益、初始买入和最终卖出成本。

限制：原始数据不是历史成分股与退市数据库，因此仍有幸存者偏差；行业分类是静态的；测试期较短且包含 2020 年冲击。不能把结果当成可直接实盘的收益承诺。
"""
    (output / "SUMMARY_ZH.md").write_text(chinese)
    create_notebook(root, output, info)


def create_notebook(root, output, info):
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [
        md("# MTH9889 — Deep Learning Enhanced Systematic Equity Strategy\n\n"
           "**GRU alpha forecasting, controlled baselines, and leakage-aware evaluation.**\n\n"
           "Companion implementation to the supplied systematic equity strategy. "
           "See the original notebook for course provenance; this notebook uses the corrected common pipeline. "
           "The report and tables below are generated from actual runs, not hand-entered results."),
        code("from pathlib import Path\nimport sys, json\nimport pandas as pd\n"
             "from IPython.display import display, Markdown, Image\n"
             "ROOT = Path.cwd()\nif not (ROOT / 'src').exists(): ROOT = ROOT.parent\n"
             "sys.path.insert(0, str(ROOT / 'src'))\n"
             f"OUT = ROOT / '{output.name}'\n"
             "from equity.config import Config\nfrom equity.experiment import run\n"
             "RUN_TRAINING = False  # True runs all data preparation, training, and portfolios\n"
             "if RUN_TRAINING:\n    OUT = run(ROOT)\n"
             "display(pd.Series(json.loads((OUT / 'config.json').read_text()), name='Configuration'))"),
        md("## Data and formation-period selection\n\n"
           "Raw vendor data stays outside Git. `scripts/fetch_data.py` retrieves and verifies "
           "the pinned course snapshot. The fixed universe uses only 2013 average volume; "
           "source survivorship and static sectors remain limitations."),
        code("display(pd.read_csv(OUT / 'universe.csv').head(15))\n"
             "display(pd.Series(json.loads((OUT / 'diagnostics.json').read_text()), name='Run audit'))"),
        md("## Architecture and training\n\n"
           "21 features → 16-unit GRU → dropout → scalar alpha score. "
           "The MLP control sees only the latest feature vector. "
           "All models use the same train/validation dates and eligible samples."),
        code("from equity.models import AlphaNet\nprint(AlphaNet(21, 16, 'gru'))\n"
             "audit = pd.read_csv(OUT / 'timing_audit.csv')\n"
             "assert (pd.to_datetime(audit.train_latest_label_exit) <= pd.to_datetime(audit.validation_first_signal)).all()\n"
             "assert (pd.to_datetime(audit.validation_latest_label_exit) <= pd.to_datetime(audit.refit_date)).all()\n"
             "display(audit)\ndisplay(Image(filename=str(OUT / 'learning_curve.png')))"),
        md("## Matched portfolio comparison\n\n"
           "The same long-only optimizer, annualized shrinkage risk model, execution dates, "
           "position/sector caps and 10-bps trading costs apply to every learned signal."),
        code("display(pd.read_csv(OUT / 'performance.csv').set_index('strategy').round(4))\n"
             "display(Image(filename=str(OUT / 'equity_drawdown.png')))"),
        md("## Ablations, prediction quality, and cost sensitivity"),
        code("display(pd.read_csv(OUT / 'signal_metrics.csv').round(4))\n"
             "display(Image(filename=str(OUT / 'ablations.png')))\n"
             "display(pd.read_csv(OUT / 'cost_sensitivity.csv').round(4))\n"
             "display(pd.read_csv(OUT / 'subperiods.csv').round(4))"),
        md("## Statistical uncertainty\n\nPaired circular block bootstrap; "
           "Holm-adjusted mean-return tests for three pre-specified comparisons. "
           "Do not interpret a favorable point estimate alone as a demonstrated improvement."),
        code("display(pd.read_csv(OUT / 'significance.csv').round(5))"),
        md("## Full analysis report"),
        code("display(Markdown((OUT / 'REPORT.md').read_text()))")
    ]
    nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    target = root / "notebooks" / ("smoke_strategy.ipynb" if info['smoke_test'] else "systematic_equity_strategy_enhanced.ipynb")
    client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(root)}})
    client.execute()
    nbf.write(nb, target)
    print(f"Executed notebook saved: {target}", flush=True)
