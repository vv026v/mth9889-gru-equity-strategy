"""Cross saved training settings with portfolio rules, without retraining."""
from pathlib import Path
from dataclasses import replace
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
from equity.data import load_panel, make_sequences
from equity.ablation import residual_scales
from equity.experiment import backtest, summarize
from equity.metrics import paired_bootstrap, holm_adjust
from equity.simple_allocation import RULES
from run_sensitivity_study import PRIMARY, LABELS, environment, test_indices, split_metrics, format_perf

SETTINGS = {
    "1y_uniform": "results_ema_training/history_52w_uniform",
    "3y_uniform": "results_ema_training/history_156w_uniform",
    "5y_uniform": "results_training_windows/history_260w",
    "3y_half26w": "results_ema_training/history_156w_half_26w",
}
SETTING_ZH = {"1y_uniform": "1年不加权", "3y_uniform": "3年不加权",
              "5y_uniform": "5年不加权", "3y_half26w": "3年/半年半衰期"}
RULE_ZH = {"mean_variance": "原优化器", "rank_proportional": "排名配仓",
           "shifted_score_proportional": "分数配仓"}


def series(bt, model):
    return bt[bt.strategy == model].sort_values("signal_date").set_index("signal_date")


def paired(a, b, cfg):
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.rf, b.rf, atol=1e-12, rtol=0)
    return paired_bootstrap(a["return"], b["return"], a.rf,
                            cfg.bootstrap_samples, cfg.bootstrap_block_weeks)


def adjust(rows, family="family"):
    df = pd.DataFrame(rows)
    for _, ix in df.groupby(family).groups.items():
        df.loc[ix, "holm_p_value"] = holm_adjust(df.loc[ix, "mean_p_value"])
    return df


def main():
    started = time.perf_counter(); cfg = Config()
    out = ROOT / "results_combinations"; out.mkdir(exist_ok=True)
    (out / "environment.json").write_text(json.dumps(environment(cfg), indent=2))
    panel = load_panel(ROOT / "data", cfg); ids = test_indices(panel, cfg)
    _, common = make_sequences(panel, 26)
    scales = residual_scales(panel, replace(cfg, train_weeks=156), ids, common)
    bts, perfs, subs, controls, validations = {}, [], [], [], []
    reference_eligibility = None
    for setting, source in SETTINGS.items():
        source = ROOT / source
        saved = pd.read_csv(source / "predictions.csv.gz", parse_dates=["signal_date"])
        preds = {m: saved[saved.model == m].pivot(index="signal_date", columns="ticker", values="prediction")
                 .reindex(index=panel.dates[ids], columns=panel.tickers).to_numpy() for m in PRIMARY}
        eligible = np.isfinite(preds["ml_ensemble"])
        if reference_eligibility is None:
            reference_eligibility = eligible
        np.testing.assert_array_equal(eligible, reference_eligibility)
        for model in PRIMARY:
            np.testing.assert_array_equal(np.isfinite(preds[model]), eligible)
        signal = pd.read_csv(source / "signal_metrics.csv").set_index("model")
        for rule_name, rule in {"mean_variance": None, **RULES}.items():
            print(f"Trading {setting} / {rule_name}", flush=True)
            dest = out / setting / rule_name; dest.mkdir(parents=True, exist_ok=True)
            bt, weights, profiles, risk = backtest(panel, ids, preds, scales, cfg, PRIMARY,
                                                  record_weights=True, weight_rule=rule)
            g = weights.groupby(["strategy", "signal_date"]).weight.sum()
            np.testing.assert_allclose(g, 1, atol=1e-9, rtol=0)
            assert weights.weight.min() >= 0 and weights.weight.max() <= cfg.max_weight + 1e-6
            sectors = pd.DataFrame({"ticker": panel.tickers, "sector": panel.sectors})
            joined = weights.merge(sectors, on="ticker", validate="many_to_one")
            assert joined.groupby(["strategy", "signal_date", "sector"]).weight.sum().max() <= cfg.sector_cap + 1e-6
            ew = weights[weights.strategy == "equal_weight"][["signal_date", "ticker", "weight"]]
            joined = weights.merge(ew, on=["signal_date", "ticker"], suffixes=("", "_equal"))
            joined["overlap"] = np.minimum(joined.weight, joined.weight_equal)
            overlap = joined.groupby(["strategy", "signal_date"]).overlap.sum().groupby("strategy").mean()
            perf = summarize(bt, profiles).reset_index()
            perf["mean_rank_ic"] = perf.strategy.map(signal.mean_rank_ic)
            perf["EqualWeight Overlap"] = perf.strategy.map(overlap)
            assert (bt.groupby("strategy").size() == 107).all() and np.isfinite(bt["return"]).all()
            for benchmark in ["equal_weight", "min_variance", "market_benchmark"]:
                if bts:
                    np.testing.assert_allclose(series(bt, benchmark)["return"],
                                               series(next(iter(bts.values())), benchmark)["return"], atol=1e-12, rtol=0)
            if rule is None:
                old = pd.read_csv(source / "backtest.csv.gz", parse_dates=["signal_date"])
                for model in PRIMARY:
                    a, b = series(bt, model), series(old, model)
                    assert a.index.equals(b.index)
                    delta = float(np.max(abs(a["return"] - b["return"])))
                    assert delta < 1e-9
                    controls.append(dict(setting=setting, model=model, max_abs_return_difference=delta))
            sub = split_metrics(bt)
            for df in (perf, sub):
                df["setting"] = setting; df["allocation"] = rule_name
            bt.to_csv(dest / "backtest.csv.gz", index=False)
            weights.to_csv(dest / "weights.csv.gz", index=False)
            perf.to_csv(dest / "performance.csv", index=False)
            risk.to_csv(dest / "risk_audit.csv", index=False)
            bts[(setting, rule_name)] = bt; perfs.append(perf); subs.append(sub)
            validations.append(dict(setting=setting, allocation=rule_name, periods=107,
                                    fully_invested=True, stock_cap=True, sector_cap=True))
    perf = pd.concat(perfs, ignore_index=True); sub = pd.concat(subs, ignore_index=True)
    perf.to_csv(out / "performance.csv", index=False); sub.to_csv(out / "subperiods.csv", index=False)
    pd.DataFrame(controls).to_csv(out / "reproduction.csv", index=False)
    for (_, _), g in perf[perf.strategy.isin(PRIMARY)].groupby(["setting", "strategy"]):
        assert g.mean_rank_ic.nunique() == 1
    original = pd.read_csv(ROOT / "results" / "backtest.csv", parse_dates=["signal_date"])
    fixed_baselines = {"equal_weight": series(original, "equal_weight"),
                       "main_ml": series(original, "ml_ensemble"),
                       "main_mlp": series(original, "mlp_ens"),
                       "local_3y_ml": series(bts[("3y_uniform", "mean_variance")], "ml_ensemble"),
                       "local_3y_mlp": series(bts[("3y_uniform", "mean_variance")], "mlp_ens")}
    rows, matched, allocations, training = [], [], [], []
    for (setting, allocation), bt in bts.items():
        a = series(bt, "gru_12w_ens")
        for benchmark, b in fixed_baselines.items():
            rows.append(dict(setting=setting, allocation=allocation, baseline=benchmark,
                             family=f"All 12 GRU vs {benchmark}", **paired(a, b, cfg)))
        for model in ["ml_ensemble", "mlp_ens"]:
            matched.append(dict(setting=setting, allocation=allocation, baseline=model,
                                family="All 24 matched GRU-model comparisons", **paired(a, series(bt, model), cfg)))
        if allocation != "mean_variance":
            allocations.append(dict(setting=setting, allocation=allocation, baseline="mean_variance",
                                    family="All 8 GRU allocation comparisons",
                                    **paired(a, series(bts[(setting, "mean_variance")], "gru_12w_ens"), cfg)))
        if setting != "3y_uniform":
            training.append(dict(setting=setting, allocation=allocation, baseline="3y_uniform",
                                 family="All 9 GRU training comparisons",
                                 **paired(a, series(bts[("3y_uniform", allocation)], "gru_12w_ens"), cfg)))
    fixed, matched, allocation_tests, training_tests = map(adjust, [rows, matched, allocations, training])
    fixed.to_csv(out / "vs_fixed_baselines.csv", index=False)
    matched.to_csv(out / "vs_matched_models.csv", index=False)
    allocation_tests.to_csv(out / "allocation_effects.csv", index=False)
    training_tests.to_csv(out / "training_effects.csv", index=False)
    primary = perf[perf.strategy == "gru_12w_ens"].copy()
    primary.to_csv(out / "gru_combinations.csv", index=False)
    winners = perf[perf.strategy.isin(PRIMARY)].sort_values("Sharpe", ascending=False).groupby("strategy", sort=False).head(1)
    winners.to_csv(out / "descriptive_best_by_model.csv", index=False)
    # One common scale across all three heatmaps, with every cell reported.
    learned = perf[perf.strategy.isin(PRIMARY)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 5), layout="constrained")
    rule_order = ["mean_variance", "rank_proportional", "shifted_score_proportional"]
    for ax, model in zip(axs, PRIMARY):
        matrix = learned[learned.strategy == model].pivot(index="setting", columns="allocation", values="Sharpe").reindex(index=SETTINGS, columns=rule_order)
        im = ax.imshow(matrix, cmap="viridis", vmin=learned.Sharpe.min(), vmax=learned.Sharpe.max(), aspect="auto")
        ax.set_xticks(range(3), ["Mean-var", "Rank", "Score"], rotation=30)
        ax.set_yticks(range(4), SETTINGS.keys()); ax.set_title(LABELS[model])
        for i in range(4):
            for j in range(3):
                ax.text(j, i, f"{matrix.iloc[i,j]:.3f}", ha="center", va="center", color="white" if matrix.iloc[i,j]<.3 else "black")
    fig.colorbar(im, ax=axs, label="Net Sharpe")
    fig.suptitle("Training x allocation: same universe, costs and caps; equal weight Sharpe 0.422")
    fig.savefig(out / "combination_sharpe.png", dpi=180); plt.close(fig)
    report(primary, perf, winners, fixed, matched, allocation_tests, training_tests, sub, out)
    (out / "validation_summary.json").write_text(json.dumps(dict(portfolio_runs=validations,
        benchmark_paths_identical=True, eligibility_identical=True, signal_ic_unchanged_by_allocation=True,
        original_optimizer_reproduction=controls, exploratory_post_selection=True), indent=2))
    print(primary[["setting", "allocation", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]].to_string(index=False), flush=True)
    print(f"Completed combinations in {time.perf_counter()-started:.1f}s", flush=True)


def report(primary, perf, winners, fixed, matched, allocation_tests, training_tests, sub, out):
    def display(frame):
        t = frame.copy()
        if "setting" in t: t["setting"] = t.setting.map(SETTING_ZH)
        if "allocation" in t: t["allocation"] = t.allocation.map(RULE_ZH)
        if "strategy" in t: t["strategy"] = t.strategy.map(LABELS)
        return format_perf(t)
    cols = ["setting", "allocation", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover", "EqualWeight Overlap"]
    text = "**训练设置与配仓交叉实验：结果与解读**\n\n"
    text += "同一107周测试期，4种训练设置×3种配仓×ML/MLP/GRU，共36个学习策略。只重新配仓，预测未重训。设置参考了此前结果，因此是探索性组合测试，不能当作新样本确认。\n\n"
    text += "1年不加权代表此前IC最好；5年不加权代表此前GRU Sharpe略高；3年半年半衰期检验IC提高但收益下降；3年不加权作同环境对照。原优化器、排名配仓、分数平移配仓都保留满仓、单股2%、行业25%、10bps成本。\n\n"
    text += "**全部12个GRU组合**\n\n" + display(primary[cols])
    text += "\n\n**ML、MLP也获得同样的配置机会**\n\n"
    text += display(perf[perf.strategy.isin(["ml_ensemble", "mlp_ens"])][["setting", "allocation", "strategy", "mean_rank_ic", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]])
    text += "\n\n**各模型最高Sharpe配置，仅作事后描述**\n\n"
    text += display(winners[["strategy", "setting", "allocation", "CAGR", "Sharpe", "Max Drawdown", "Avg Turnover"]])
    text += "\n\n等权：Sharpe 0.422、CAGR 9.93%；零alpha最小方差：Sharpe 0.355、CAGR 7.11%。团队main固定ML/MLP Sharpe为0.131/0.176，额外同平台3年对照为0.121/0.197，不能把环境差异算成训练收益。\n\n"
    text += "**每个GRU组合与固定基准比较**\n\n"
    text += fixed[["setting", "allocation", "baseline", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\n均值差及区间为年化小数，0.01=1个百分点，不是CAGR之差。每个固定基准12项Holm；同时报主线保存基准与本机重训基准。\n\n"
    text += "**同训练、同配仓的GRU vs ML/MLP**\n\n"
    text += matched[["setting", "allocation", "baseline", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\n这24项一起Holm校正，用来区分GRU优势与共同的配仓改进。\n\n"
    text += "**配仓效应：同一GRU预测相对原优化器**\n\n"
    text += allocation_tests[["setting", "allocation", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\n**训练效应：同配仓下相对3年不加权GRU**\n\n"
    text += training_tests[["setting", "allocation", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "holm_p_value"]].to_markdown(index=False, floatfmt=".4f")
    text += "\n\n配仓效应8项、训练效应9项分别Holm；采用8周block bootstrap、2000次。Sharpe差区间在对应CSV中。校正不能消除这组设置来自已有测试结果的选择偏差。\n\n"
    best = primary.loc[primary.Sharpe.idxmax()]
    text += f"**如何讲结论**\n\n本次GRU最高Sharpe组合是{SETTING_ZH[best.setting]}＋{RULE_ZH[best.allocation]}：Sharpe {best.Sharpe:.3f}，CAGR {best.CAGR:.2%}，最大回撤 {best['Max Drawdown']:.2%}。这只是12组中的最高点估计。\n\n"
    equal = fixed[fixed.baseline == "equal_weight"]
    text += f"12个GRU中，Sharpe高于等权的有{int((primary.Sharpe>.4217391407607399).sum())}个；相对等权的正均值收益差在Holm校正后显著的有{int(((equal.annual_mean_difference>0)&(equal.holm_p_value<.05)).sum())}个。"
    text += f"同配置对ML/MLP的24项比较中，显著正均值优势有{int(((matched.annual_mean_difference>0)&(matched.holm_p_value<.05)).sum())}项。\n\n"
    text += "相同信号换配仓IC完全不变。若简单配仓提高Sharpe且持仓接近等权，改善可能主要来自减少原配置的不利倾斜；不能把接近等权的市场收益全部归给预测能力。若更换训练设置的改善很小，而同一配仓下ML/MLP也改善，则不能声称只有GRU或某个训练窗口有效。\n\n"
    text += "**2020前后（GRU）**\n\n" + display(sub[sub.strategy == "gru_12w_ens"][["setting", "allocation", "period", "CAGR", "Sharpe", "Weeks"]])
    text += "\n\n**验证**\n\n所有36个学习策略及共同基准的满仓、上限、107期收益、共同有效股票和基准路径通过断言；原优化器对4组保存结果的逐周收益差小于1e-9。预测来自已审计的训练窗口及EMA实验。\n\n"
    text += "![Sharpe grid](combination_sharpe.png)\n\n复现：`python scripts/run_combination_study.py`。设计见 [COMBINATION_STUDY_PLAN](../docs/COMBINATION_STUDY_PLAN.md)。\n"
    (out / "REPORT_ZH.md").write_text(text)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
