"""Audit return/Sharpe comparisons and test paired weekly Rank IC differences.

Uses saved 1/3/5-year predictions; does not train or change any trading rule.
Matches the original study: 8-week circular blocks, 2,000 draws, seed 42.
Holm families: two GRU contrasts; four secondary ML/MLP contrasts, separately
for mean returns and IC. Sharpe has a direct percentile difference interval;
the return-mean p-value must not be presented as a Sharpe p-value.
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from equity.metrics import block_indices, paired_bootstrap, holm_adjust

OUT = ROOT / "results_training_windows"
MODELS = ["ml_ensemble", "mlp_ens", "gru_12w_ens"]
SAMPLES, BLOCK, SEED = 2000, 8, 42


def main():
    ic, backtests, weekly = {}, {}, []
    reference = None
    for weeks in [52, 156, 260]:
        folder = OUT / f"history_{weeks}w"
        preds = pd.read_csv(folder / "predictions.csv.gz")
        bt = pd.read_csv(folder / "backtest.csv.gz")
        signal = pd.read_csv(folder / "signal_metrics.csv").set_index("model")
        for model in MODELS:
            p = preds[preds.model == model].sort_values(["signal_date", "ticker"])
            aligned = p.set_index(["signal_date", "ticker"]).target
            if reference is None:
                reference = aligned
            assert reference.index.equals(aligned.index)
            np.testing.assert_allclose(reference, aligned, atol=1e-12, rtol=0)
            series = p.groupby("signal_date", sort=True).apply(
                lambda g: g.prediction.corr(g.target, method="spearman"))
            assert len(series) == 107 and np.isfinite(series).all()
            np.testing.assert_allclose(series.mean(), signal.loc[model, "mean_rank_ic"], atol=1e-12, rtol=0)
            ic[(weeks, model)] = series
            weekly.append(pd.DataFrame({"signal_date": series.index, "history_weeks": weeks,
                                        "model": model, "rank_ic": series.to_numpy()}))
            b = bt[bt.strategy == model].sort_values("signal_date").set_index("signal_date")
            assert b.index.equals(series.index)
            backtests[(weeks, model)] = b

    n = 107
    rng = np.random.default_rng(SEED)
    ids = np.array([block_indices(n, BLOCK, rng) for _ in range(SAMPLES)])
    old = pd.read_csv(OUT / "significance_vs_3y.csv")
    rows = []
    for model in MODELS:
        for weeks in [52, 260]:
            a, b = backtests[(weeks, model)], backtests[(156, model)]
            assert a.index.equals(b.index)
            for col in ["entry_date", "exit_date"]:
                assert a[col].equals(b[col])
            np.testing.assert_allclose(a.rf, b.rf, atol=1e-12, rtol=0)
            perf = paired_bootstrap(a["return"], b["return"], a.rf, SAMPLES, BLOCK, SEED)
            saved = old[(old.model == model) & (old.strategy == weeks)].iloc[0]
            for key in perf:
                np.testing.assert_allclose(perf[key], saved[key], atol=1e-12, rtol=0)
            diff = (ic[(weeks, model)] - ic[(156, model)]).to_numpy()
            observed = diff.mean()
            boots = diff[ids].mean(axis=1)
            centered = (diff - observed)[ids].mean(axis=1)
            pval = (1 + np.sum(np.abs(centered) >= abs(observed))) / (SAMPLES + 1)
            rows.append({"model": model, "candidate_weeks": weeks, "baseline_weeks": 156,
                         "family": "Primary GRU" if model == "gru_12w_ens" else "Secondary ML/MLP",
                         **perf, "mean_ic_difference": observed,
                         "ic_ci_low": np.quantile(boots, .025), "ic_ci_high": np.quantile(boots, .975),
                         "ic_p_value": pval})
    result = pd.DataFrame(rows)
    for _, ix in result.groupby("family").groups.items():
        result.loc[ix, "ic_holm_p"] = holm_adjust(result.loc[ix, "ic_p_value"])
        result.loc[ix, "mean_holm_p"] = holm_adjust(result.loc[ix, "mean_p_value"])
    result.to_csv(OUT / "history_difference_tests.csv", index=False)
    pd.concat(weekly, ignore_index=True).to_csv(OUT / "weekly_rank_ic.csv", index=False)
    (OUT / "history_difference_validation.json").write_text(json.dumps({
        "date_target_and_risk_free_alignment": True,
        "weekly_ic_reproduces_saved_metrics": True,
        "returns_and_sharpe_intervals_reproduce_original_tests": True,
        "weeks": n, "block_weeks": BLOCK, "samples": SAMPLES, "seed": SEED,
        "exploratory_same_test_period": True,
        "sharpe_p_value": "not computed; use direct Sharpe-difference CI, not return-mean p-value"
    }, indent=2))
    selected = result[result.candidate_weeks == 52]
    print(selected[["model", "sharpe_difference", "sharpe_ci_low", "sharpe_ci_high",
                    "mean_ic_difference", "ic_ci_low", "ic_ci_high", "ic_p_value", "ic_holm_p",
                    "annual_mean_difference", "mean_p_value", "mean_holm_p"]].to_string(index=False))
    report = "# 三年改为一年：配对显著性检验\n\n"
    report += "固定原配仓、同一107周、同环境重训，1年减3年。先按每周100只股票计算Spearman Rank IC，再比较两条周IC序列；不把107×100条股票观察当成独立样本。\n\n"
    report += selected.to_markdown(index=False, floatfmt=".6f")
    report += "\n\n方法：8周配对循环块bootstrap，2,000次，种子42。相同索引同时抽取两种窗口的收益、无风险收益和周IC，保留共同市场冲击及局部时间依赖。收益均值及IC的双侧p值来自零假设下中心化的配对差；95%区间为逐项百分位区间。\n\n"
    report += "Holm分别校正收益均值和IC：GRU比较1年/5年对3年，共2项；ML/MLP构成4项次要比较。Sharpe直接报告两策略Sharpe差的95%区间，收益均值的p值不是Sharpe的p值。年化均值差是周均差×52，不是CAGR之差。\n\n"
    report += "所有原收益及Sharpe比较复现到1e-12；逐周IC均值与保存指标一致。未重新训练，未改变仓位、成本或样本。当前分析是反复使用同一测试期的探索，未校正跨轮参数选择，也没有正式检验模型与训练历史的交互效应。未达到显著性不等于证明没有效果。\n"
    (OUT / "HISTORY_DIFFERENCE_TESTS_ZH.md").write_text(report)


if __name__ == "__main__":
    main()
