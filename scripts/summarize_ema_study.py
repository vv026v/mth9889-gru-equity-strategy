"""Independently audit completed EMA outputs and write the Chinese explanation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_ema_training"


def main():
    universe = pd.read_csv(ROOT / "results" / "universe.csv")
    checks = []
    variants = sorted(OUT.glob("history_*"))
    assert len(variants) == 6
    for folder in variants:
        assert (folder / "complete.json").exists()
        weights = pd.read_csv(folder / "weights.csv.gz")
        assert np.isfinite(weights.weight).all()
        assert weights.weight.min() >= 0 and weights.weight.max() <= .020001
        groups = ["strategy", "signal_date"]
        np.testing.assert_allclose(weights.groupby(groups).weight.sum(), 1, atol=1e-9, rtol=0)
        joined = weights.merge(universe[["ticker", "sector"]], on="ticker", validate="many_to_one")
        assert len(joined) == len(weights)
        assert joined.groupby(groups + ["sector"]).weight.sum().max() <= .250001
        bt = pd.read_csv(folder / "backtest.csv.gz")
        assert (bt.groupby("strategy").size() == 107).all()
        assert np.isfinite(bt["return"]).all()
        logs = pd.read_csv(folder / "training_log.csv")
        assert len(logs) == 63 and logs.refit_date.nunique() == 9
        assert logs.refit_on_all.all()
        signal = pd.read_csv(folder / "signal_metrics.csv")
        primary = signal[signal.model.isin(["ml_ensemble", "mlp_ens", "gru_12w_ens"])]
        assert (primary.ic_dates == 107).all() and (primary.undefined_ic_dates == 0).all()
        checks.append(dict(variant=folder.name, periods=107, refits=9, training_rows=len(logs),
                           full_investment=True, stock_cap=True, sector_cap=True, finite=True))
    audit_path = OUT / "validation_summary.json"
    audit = json.loads(audit_path.read_text()); audit["independent_checks"] = checks
    audit_path.write_text(json.dumps(audit, indent=2))
    combined = pd.read_csv(OUT / "combined_metrics.csv")
    compare = pd.read_csv(OUT / "comparisons_vs_uniform.csv")
    benchmark = pd.read_csv(OUT / "comparisons_vs_equal_weight.csv")
    primary = combined[combined.strategy == "gru_12w_ens"].copy()
    primary["训练窗口"] = primary.history_weeks.map({52: "1年", 156: "3年"})
    primary["时间权重"] = primary.weighting.map({"uniform": "不加权", "half_26w": "半年半衰期", "half_13w": "季度半衰期"})
    primary["平均IC"] = primary.mean_rank_ic.map(lambda x: f"{x:.4f}")
    primary["年化收益"] = primary.CAGR.map(lambda x: f"{x:.2%}")
    primary["Sharpe"] = primary.Sharpe.map(lambda x: f"{x:.3f}")
    primary["最大回撤"] = primary["Max Drawdown"].map(lambda x: f"{x:.2%}")
    primary["换手"] = primary["Avg Turnover"].map(lambda x: f"{x:.2%}")
    weights = pd.read_csv(OUT / "weight_audit.csv")
    weights = weights[weights.stage == "final_refit"].groupby("variant")[["effective_weeks", "recent_26w_weight_share"]].mean().reset_index()
    weights["recent_26w_weight_share"] = weights.recent_26w_weight_share.map(lambda x: f"{x:.1%}")
    stat = compare[compare.model == "gru_12w_ens"].copy()
    for col in ["annual_mean_difference", "mean_ci_low", "mean_ci_high"]:
        stat[col] = stat[col].map(lambda x: f"{x*100:+.2f} pp")
    content = "**EMA式训练加权：实验与结论**\n\n"
    content += "本实验与团队main讲解分开，保存在vv_tmp。这里EMA指历史训练样本的指数衰减权重，不是对预测信号做移动平均，也不是改变股票持仓权重。\n\n"
    content += "**结论：本次四种加权GRU的Sharpe均低于各自不加权对照。** 一年窗口加权后IC也下降；三年窗口IC上升但收益下降。没有显著的IC改善；一年窗口+半年半衰期的年化平均收益差为−1.93个百分点，95%区间[−3.42,−0.52]个百分点，Holm p≈0.040，是显著变差而非改善。其余GRU收益差不显著。\n\n"
    content += "**怎么做**\n\n权重 ∝ 2^(−样本年龄/半衰期)。半年半衰期：最新样本权重1，半年前1/2，一年前1/4；季度半衰期衰减更快。固定1年、3年窗口，各做不加权、26周、13周半衰期，共6组，全部重新训练。\n\n"
    content += "GRU和MLP按日期加权相关性损失；传统ML使用日期对应的样本权重。验证与样本外评价仍等权。其他条件相同：三种子、12周GRU输入、26周验证、13周重训、原优化器、10bps成本、107测试周。alpha尺度固定156周。\n\n"
    content += "**GRU结果**\n\n" + primary[["训练窗口", "时间权重", "平均IC", "年化收益", "Sharpe", "最大回撤", "换手"]].to_markdown(index=False)
    content += "\n\n股票等权基准Sharpe约0.422，年化收益9.93%，在全部6组相同。这里的3年不加权是本机重跑对照，Sharpe约0.182；不要与main保存的0.205混为同一次运行。两组不加权逐周收益均核对先前本机实验。\n\n"
    content += "**相对同窗口不加权：可靠性**\n\n"
    content += stat[["variant", "mean_ic_difference", "ic_ci_low", "ic_ci_high", "ic_holm_p", "annual_mean_difference", "mean_ci_low", "mean_ci_high", "mean_holm_p"]].to_markdown(index=False, floatfmt=".4f")
    content += "\n\n收益差是平均周收益差×52，不是CAGR差。GRU有4个对照比较，IC与收益分别Holm校正；ML/MLP是8项次要比较。区间是逐项95% block-bootstrap区间，不是同时置信区间。\n\n"
    others = combined[combined.strategy.isin(["ml_ensemble", "mlp_ens"])][["history_weeks", "weighting", "strategy", "mean_rank_ic", "CAGR", "Sharpe"]].copy()
    others["CAGR"] = others.CAGR.map(lambda x: f"{x:.2%}")
    content += "**其他模型**\n\n" + others.to_markdown(index=False, floatfmt=".4f")
    content += "\n\n传统ML的Sharpe点估计有所提高，MLP变化不一致；它们的收益差和IC差都没有通过各自次要比较的Holm校正，因此不能推广成所有模型都显著变差，也不能说EMA已得到可靠支持。\n\n"
    subs = pd.read_csv(OUT / "subperiods.csv")
    subs = subs[subs.strategy == "gru_12w_ens"]
    content += "**2020前后：描述性检查**\n\n" + subs.pivot(index="variant", columns="period", values="Sharpe").to_markdown(floatfmt=".3f")
    content += "\n\n三年窗口的两种加权在2020前Sharpe略高，在2020段从不加权约−0.092降至约−0.216，未观察到应对2020变化的交易优势；这只是该短子样本的描述，不是疫情或加权失效机制的因果证明。\n\n"
    content += "\n\n**指数加权实际减少了多少历史信息**\n\n" + weights.to_markdown(index=False, floatfmt=".1f")
    content += "\n\neffective_weeks = (Σw)²/Σw²，只度量权重集中度，不代表这些周在统计上独立。3年季度半衰期虽保留156周，但远期权重已极低，不能把它当成拥有156个等权周的信息量。\n\n"
    content += "**怎样解读**\n\n"
    for weeks in (52, 156):
        group = combined[(combined.history_weeks == weeks) & (combined.strategy == "gru_12w_ens")].set_index("weighting")
        base = group.loc["uniform"]
        content += f"{weeks//52}年窗口：不加权IC {base.mean_rank_ic:.4f}、Sharpe {base.Sharpe:.3f}。"
        for rule, label in [("half_26w", "半年半衰期"), ("half_13w", "季度半衰期")]:
            row = group.loc[rule]
            content += f"{label}IC {row.mean_rank_ic:.4f}、Sharpe {row.Sharpe:.3f}。"
        content += "\n\n"
    primary_stats = compare[compare.model == "gru_12w_ens"]
    content += f"GRU校正后显著的平均IC差 {int((primary_stats.ic_holm_p<.05).sum())}/4 项；平均收益差 {int((primary_stats.mean_holm_p<.05).sum())}/4 项。"
    secondary = compare[compare.model != "gru_12w_ens"]
    content += f"ML/MLP次要比较：IC差 {int((secondary.ic_holm_p<.05).sum())}/8 项；收益差 {int((secondary.mean_holm_p<.05).sum())}/8 项。"
    positive = (benchmark.annual_mean_difference > 0) & (benchmark.mean_holm_p < .05)
    content += f"全部模型×配置相对股票等权，显著正收益改善 {int(positive.sum())}/18 项。\n\n"
    content += "不能因为某个加权参数在该测试期数值最高就宣布最优。缩短窗口或指数加权都在近期适应与有效样本量之间取舍；当前短窗口仍保留26周验证，初次拟合只有25周，是设计限制。这是同一个已知测试期上的探索，若要选择部署参数，需要新的未使用数据或嵌套验证。\n\n"
    content += "全部6组通过持仓预算、股票/行业上限、成熟标签和purge审计；两组uniform复现通过。完整CSV、分段表现、Sharpe差区间和图见 [详细实验报告](../results_ema_training/REPORT_ZH.md)。\n"
    (ROOT / "docs" / "EMA_FINDINGS_ZH.md").write_text(content)
    print("Audited six variants; wrote docs/EMA_FINDINGS_ZH.md")


if __name__ == "__main__":
    main()
