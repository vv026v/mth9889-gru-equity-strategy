# Additional Experiments：保留行业权重、行业内等权

对应 PPT 的 “Same sectors, equal weights within each sector” 对照。这里补齐原来仅在本地 `analyze_holdings.py` 中的这部分复现代码；没有重新训练，也没有新增实验或改变 PPT 数值。

## 复现

在仓库根目录、按主 README 安装依赖后运行：

```bash
# 仅在缺少课程数据时执行；使用仓库已有的下载与哈希校验流程。
python scripts/fetch_data.py
python scripts/run_sector_control.py
python -m pytest -q tests/test_sector_control.py
```

如果数据在其他位置，使用 `--data-dir /path/to/course-data`；`--output-dir /path/to/output` 可将复现结果写到另一个目录。默认输出为本目录。价格和元数据仍按 [数据说明](../data/README.md) 获取，不随本次代码补充重新发布。

输入持仓和原回测已经在仓库中：

- [一年 GRU、排名配仓的持仓](../results_combinations/1y_uniform/rank_proportional/weights.csv.gz)
- [同一实验的原回测](../results_combinations/1y_uniform/rank_proportional/backtest.csv.gz)
- [PPT 已归档的结果摘要](../slides/data/additional_holdings.csv)

## 做了什么

对每个信号周、每个行业，先把原 GRU 的个股权重相加得到行业总权重，再除以该行业在固定股票池中的股票数量。股票池仍为原来的 100 只；每周的行业总权重不变，行业内个股权重相同。代码按日期和 ticker 对齐持仓，不依赖 CSV 行顺序。

使用现有 `portfolio_step` 重新计算 107 个持有期的收益：前期持仓先随价格漂移，再按新目标交易；10 bps 单边金额成本包含初始建仓与最终清仓。周均再平衡换手率按项目原口径排除初始建仓及末次清仓。保持 2% 个股上限、25% 行业上限和满仓多头。

核心变换在 [sector_control.py](../src/equity/sector_control.py)，输入对齐、回测、检验和结果校验在 [run_sector_control.py](../scripts/run_sector_control.py)。没有包含本地大脚本的置换、主动权重缩放或其他未用于这页 PPT 的分析。

## 结果

| 组合 | CAGR | Sharpe | 平均每周换手率 |
|---|---:|---:|---:|
| 原一年 GRU＋排名配仓 | 10.4637% | 0.436610 | 12.1861% |
| 普通等权 | 9.9295% | 0.421739 | 2.7808% |
| 保留 GRU 行业权重、行业内等权 | 10.6905% | 0.441887 | 5.8799% |

**原 GRU 减行业内等权对照**：年化平均收益差为 **−0.2295 个百分点**，95% 区间 **[−2.1918, +1.8076]**，双侧均值收益检验 **p=0.8196**。Sharpe 差为 −0.005277，95% 区间 [−0.068524, +0.075367]。这些差异没有得到显著性支持，不能据此断言对照组合显著更好。

检验沿用原本地分析：按相同周索引进行 8 周循环块 bootstrap，2,000 次，随机种子 42。`mean_p_value` 是未校正的均值收益差 p 值，不是 Sharpe 的 p 值；年化平均收益差也不是 CAGR 之差。CSV 中还保留原 GRU 对普通等权的原始配对检验。PPT 左侧的 **Holm p=1.00** 来自已发布的 [12 个 GRU 配置对等权比较](../results_combinations/vs_fixed_baselines.csv)，不是把这里两项检验重新校正所得。

该对照保留了模型的行业配置，只检验行业内个股倾斜是否增加价值，不能排除行业选择的贡献。模型是在同一测试期上挑选的，样本又较短；这仍是探索性诊断，未显著不等于证明零选股能力。

## 文件和校验

- `performance.csv`：三个组合的指标。
- `backtest.csv`：三个组合的逐周收益、执行日期、成本和换手率。
- `control_weights.csv.gz`：行业内等权对照每周每只股票的目标权重。
- `sector_weights.csv`：原 GRU 与对照每周的行业总权重，供核对两者一致。
- `paired_comparisons.csv`：原 GRU 分别减普通等权、行业内等权对照的检验。
- `validation.json`：输入文件哈希、日期范围、约束和归档指标的复现校验。

脚本在写结果前会检查日期及股票顺序、执行时点、无风险收益、每周行业权重、等权性、个股和行业上限，以及原 GRU／普通等权的历史收益重现。三个组合的全部绩效指标必须与已归档 PPT 摘要在 `1e-10` 以内一致。此次整理还将对照的逐周收益、成本、换手率和两项配对检验与原本地分析核对，全部在 `1e-12` 内一致。
