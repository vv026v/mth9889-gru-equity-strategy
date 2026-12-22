# Experiment notes: how fresh the training information is, and what allocation changes

MTH9889 · Supplementary experiments and conclusions · 22 December 2026

**One-sentence conclusion: the training window affects the GRU, but "the more weight on recent data the better" is not confirmed. Once predictions are held fixed, the allocation rule moves this backtest more than the training choices do. Even so, the weak performance cannot be blamed entirely on allocation, and no stable stock-selection skill beyond equal weight has been confirmed.**

## Answering the two readings we started with

| Original reading | How far the data supports it | Suggested wording |
| --- | --- | --- |
| One year is slightly better, EMA may improve it further, so the GRU needs more up-to-date information | One-year GRU beats three-year. But under the original optimizer the five-year Sharpe is slightly higher, and EMA does not improve further | The GRU is sensitive to the history range. The value of recent information is a possible explanation, with no monotone pattern behind it |
| Changing holdings makes a big difference, so the problem is allocation, not the model | With the same model and the same predictions, changing the allocation changes return and Sharpe a lot. ML and MLP benefit too | Results depend strongly on how the signal is turned into holdings. Original strategy returns alone cannot judge model quality, and a weak model signal cannot be ruled out |

"A large change in the number" does not mean "statistically significant". Throughout, we separate the observed difference from the strength of the evidence.

## What exactly are we taking apart

Pipeline: historical data → model predicts next week's FF5-adjusted return rank → allocation rule produces stock weights → realized stock returns and trading costs → portfolio performance.

The first group of experiments changes the history the model sees: 1/3/5 years, and whether recent training samples are up-weighted. The second group fixes the predictions and changes the allocation. The third group checks whether the better-looking portfolio is just closer to equal weight, and how much its active positions contribute.

ML is an ensemble of ElasticNet, random forest and XGBoost. MLP is a small feed-forward network on the current features. GRU uses the past 12 weeks of feature sequences. The comparisons include the different models, plus equal weight and a zero-alpha minimum-variance strategy on the same stock universe.

## Common conditions for a fair comparison

Same test period: November 2018 to November 2020, 107 weekly holding periods. 100 stocks. Weekly signal, execution at the next trading day's close. Neural networks are 3-seed ensembles retrained every 13 weeks. Fully invested long-only, 2% per-stock cap, 25% sector cap, trading cost of 10 bps on traded value. CAGR and Sharpe in the result tables are computed on after-cost returns.

Rank IC is the weekly cross-sectional Spearman correlation between the predicted rank and the realized target rank, averaged over 107 weeks. CAGR is the compound annual return. Sharpe is excess return per unit of volatility. The three measure different things and cannot substitute for one another.

**These experiments reuse the same known test period over and over, so they are exploratory. The best portfolio value is not a parameter setting confirmed on a new test set.**

---

# 1  Changing the training history: where does one year help?

First fix the original optimizer and change only the window of mature labels available. All runs below are reruns on the same machine with a consistent comparison. Each cell is "mean IC / after-cost Sharpe".

| Model | 1 year: IC / Sharpe | 3 years: IC / Sharpe | 5 years: IC / Sharpe |
| --- | --- | --- | --- |
| ML | 0.0319 / 0.113 | 0.0311 / 0.121 | 0.0239 / 0.236 |
| MLP | 0.0347 / 0.169 | 0.0285 / 0.197 | 0.0142 / 0.248 |
| GRU | 0.0433 / 0.262 | 0.0214 / 0.182 | 0.0154 / 0.267 |

**Observation 1: one-year GRU beats three-year, but one year is not best across the board.** Going from three years to one year, GRU IC rises from 0.0214 to 0.0433, Sharpe from 0.182 to 0.262, CAGR from 2.86% to 4.93%. But the five-year Sharpe is 0.267 and CAGR 5.05%, slightly above one year, even though its IC is only 0.0154. So IC ranks 1 year > 3 years > 5 years, while trading Sharpe does not follow the same pattern.

**Observation 2: the trading improvement from a shorter window does not show up in ML and MLP.** From three years to one year, ML Sharpe falls from 0.121 to 0.113 and MLP from 0.197 to 0.169. Both have higher five-year Sharpe than at one or three years. This is a descriptive pattern that differs from the GRU.

But the one-year IC is also higher than the three-year IC for both ML and MLP, so "short-term information only helps the GRU" does not hold. We also ran no formal model × training-window interaction test showing that the GRU's gain from short history is significantly larger than the other models'. An up for one model and a down for another does not establish a different mechanism.

## What explanation does this support?

Recent market relationships may be more relevant than older ones, and the GRU may be more sensitive to the sample range. That works as an explanatory hypothesis. Changing the window also changes the training sample size, the share of validation inside the window, and fitting stability, so the whole change cannot be attributed to "stale information" alone.

The history caps of 52/156/260 weeks include the 26-week validation and the purge. In the epoch-selection stage the first trainable weeks are about 25/129/usually 233; the model is then refit on the full mature-label window for the chosen number of epochs. The five-year group has only 251 weeks available at first and reaches 260 later. The GRU input sequence is still 12 weeks: training history and the input length of a single prediction are two different things.

## How reliable is the improvement?

One-year versus three-year GRU: annualized mean-return difference +2.12 percentage points, 95% interval [−0.71, +5.10], Holm p ≈ 0.324. Five-year versus three-year: +1.87 points, interval [−2.32, +6.80], p ≈ 0.424. Neither is enough to confirm a stable improvement. These are weekly mean return differences × 52, not differences of CAGRs.

**What this slide can say: shortening to one year improved the GRU's IC and trading results in this sample, while the ML and MLP Sharpe did not improve with it. But the five-year GRU Sharpe is also good, so the window effect is not simply "shorter is better".**

---

# 2  EMA weighting: is there a "more recent is better" pattern?

EMA-style weights apply to training samples: the weight is proportional to 2 raised to the power of minus sample age divided by the half-life. A 26-week half-life means a sample from half a year ago gets half the weight of the newest one. 13 weeks favours recent data even more. It does not smooth predictions and does not apply an EMA to the holdings. Validation and test evaluation are not time-weighted.

Each cell is "mean IC / after-cost Sharpe". All rows still use the original optimizer.

| Training setting | ML: IC / Sharpe | MLP: IC / Sharpe | GRU: IC / Sharpe |
| --- | --- | --- | --- |
| 1 year / unweighted | 0.0319 / 0.113 | 0.0347 / 0.169 | 0.0433 / 0.262 |
| 1 year / 26-week half-life | 0.0280 / 0.161 | 0.0307 / 0.132 | 0.0362 / 0.184 |
| 1 year / 13-week half-life | 0.0257 / 0.167 | 0.0235 / 0.177 | 0.0309 / 0.218 |
| 3 years / unweighted | 0.0311 / 0.121 | 0.0285 / 0.197 | 0.0214 / 0.182 |
| 3 years / 26-week half-life | 0.0332 / 0.151 | 0.0347 / 0.135 | 0.0347 / 0.137 |
| 3 years / 13-week half-life | 0.0216 / 0.148 | 0.0229 / 0.151 | 0.0291 / 0.110 |

## The actual GRU pattern

One-year group: the more the weighting emphasizes recent data, the lower the IC, from 0.0433 to 0.0362 to 0.0309. Both EMA versions have lower Sharpe than the unweighted run, and 0.262 → 0.184 → 0.218 is not a monotone improvement either.

Three-year group: moderate weighting lifts IC from 0.0214 to 0.0347, and a shorter half-life brings it back to 0.0291. Sharpe, though, gets steadily worse, 0.182 → 0.137 → 0.110. For the three-year group the ranking metric has a positive point-estimate response to moderate weighting, but trading performance does not benefit.

## Do the other models support a GRU-specific advantage?

No. For traditional ML, in the six comparisons the four EMA versions all have higher Sharpe than their unweighted counterpart. MLP goes up in some and down in others. So the data do not fit the expected story that "EMA only helps the GRU and does nothing or hurts ML/MLP".

None of the four GRU EMA IC differences passes the Holm correction. For one year with a 26-week half-life, the annualized mean-return difference is about −1.93 points, interval [−3.42, −0.52], Holm p ≈ 0.040, which is evidence of getting worse. The IC and return differences for ML/MLP are all non-significant after correction within their comparison families.

## Why don't a shorter history and EMA necessarily move together?

One year unweighted keeps one year with every week inside equally important. Three years with EMA keeps older samples but lowers their influence, so the two are not equivalent. Favouring recent data also cuts the effective sample size and adds noise: by weight concentration, one year with a 13-week half-life has about 33 effective weeks, and three years with a 13-week half-life about 37.5. That does not mean those weeks are statistically independent.

**What this slide can say: we used EMA to test further the guess that "recent information is more valuable", and saw no consistent improvement. The results fit a trade-off between adapting to recent data and retaining training information better than "newer is better".**

---

# 3  Training settings × allocation: putting the earlier results together

Each cell is "CAGR / Sharpe". The "main original 3-year" rows use the team's saved predictions; the other rows are retrained on the same machine. Moving across a row changes the allocation with identical predictions, so IC does not change.

| Model | Training setting | Original optimizer | Rank allocation | Score allocation |
| --- | --- | --- | --- | --- |
| ML | main original 3-year | 1.39% / 0.131 | 9.68% / 0.412 | 10.23% / 0.430 |
| ML | 1 year unweighted | 0.88% / 0.113 | 10.28% / 0.427 | 10.16% / 0.426 |
| ML | 3 years unweighted | 1.15% / 0.121 | 9.06% / 0.393 | 9.82% / 0.417 |
| ML | 5 years unweighted | 4.25% / 0.236 | 9.49% / 0.415 | 9.99% / 0.429 |
| ML | 3 years EMA 26 weeks | 1.97% / 0.151 | 9.40% / 0.403 | 9.18% / 0.397 |
| MLP | main original 3-year | 2.66% / 0.176 | 9.14% / 0.398 | 9.67% / 0.415 |
| MLP | 1 year unweighted | 2.41% / 0.169 | 8.57% / 0.378 | 9.30% / 0.401 |
| MLP | 3 years unweighted | 3.21% / 0.197 | 8.95% / 0.392 | 9.55% / 0.411 |
| MLP | 5 years unweighted | 4.55% / 0.248 | 8.54% / 0.388 | 9.60% / 0.419 |
| MLP | 3 years EMA 26 weeks | 1.54% / 0.135 | 8.40% / 0.372 | 9.24% / 0.399 |
| GRU | main original 3-year | 3.46% / 0.205 | 10.17% / 0.432 | 10.17% / 0.431 |
| GRU | 1 year unweighted | 4.93% / 0.262 | 10.46% / 0.437 | 10.27% / 0.432 |
| GRU | 3 years unweighted | 2.86% / 0.182 | 9.91% / 0.423 | 9.95% / 0.423 |
| GRU | 5 years unweighted | 5.05% / 0.267 | 9.46% / 0.417 | 9.99% / 0.431 |
| GRU | 3 years EMA 26 weeks | 1.46% / 0.137 | 8.69% / 0.379 | 9.42% / 0.403 |
| Equal weight | common benchmark | 9.93% / 0.422 | 9.93% / 0.422 | 9.93% / 0.422 |
| Minimum variance | zero-alpha benchmark | 7.11% / 0.355 | — | — |

Original optimizer: chooses holdings from expected returns, covariance and a weight penalty. Rank allocation: rank the 100 stocks from lowest to highest as 1 to 100 and split capital in proportion to rank. Score allocation: clip the cross-sectional z-score at ±3, add 3.01 to make it positive, then allocate in proportion. All three keep the same stocks, sector caps and costs. The simple rules do not use a covariance objective.

**Read down the column to judge the training setting and across the row to judge the allocation. To compare across models, both training and allocation should be matched.** For example, with one year plus rank allocation, GRU/ML/MLP Sharpe is 0.437/0.427/0.378. Comparing the new GRU only against ML under the old optimizer would credit the allocation gain to the model.

The main original GRU Sharpe is 0.205 and the local three-year control is 0.182. These are saved results from different runs and cannot be treated as the gain from a training-setting change. Training experiments should use the local three-year run as the control. This table holds 36 new combinations, 9 main-prediction allocation combinations and the common benchmarks. It is not a full grid of every EMA setting and every allocation.

---

# 4  Allocation matters a lot, so why can't we say the model is fine?

## Facts we can confirm directly

Fix the one-year GRU predictions and go from the original optimizer to rank allocation: CAGR rises from 4.93% to 10.46% and Sharpe from 0.262 to 0.437. Fix main's ML predictions and make the same switch: Sharpe goes from 0.131 to 0.412. MLP goes from 0.176 to 0.398. Changing the allocation alone is enough to change these realized backtest results a great deal, so a return level is not a property of the model alone.

For the one-year GRU, the rank-allocation Sharpe difference between three years and one year is only about 0.014. Switching allocation on the same one-year predictions differs by about 0.174. As point estimates for these settings, the allocation change is larger than this training-window change. Of the 8 allocation return comparisons in the GRU cross experiment, none reaches 5% significance after Holm correction, so "large" cannot automatically be written as "statistically significant".

## Why we still can't rule out a weak model signal

First, the simple allocation is closer to equal weight, and equal weight itself does well. The improvement may come from cutting unhelpful active bets rather than from realizing the predictions more accurately.

Second, IC measures the target rank over all stocks, while trading return depends on the actual capital weights, sector and risk exposures, realized total stock returns, costs and the return path. The target is FF5-adjusted, which does not mean the held portfolio is FF5-neutral. A higher IC therefore does not necessarily increase portfolio return.

Third, for the three-year EMA 26-week run versus three-year unweighted, IC rises from 0.0214 to 0.0347, yet Sharpe falls under all three allocations: original optimizer 0.182 → 0.137; rank 0.423 → 0.379; score 0.423 → 0.403. Switching to a simple allocation still did not realize the IC gain, so the original optimizer cannot be the only thing to blame.

## Does the best combination reliably beat equal weight?

| Metric | One-year GRU + rank | Equal weight |
| --- | --- | --- |
| CAGR | 10.46% | 9.93% |
| Sharpe | 0.437 | 0.422 |
| Max drawdown | −39.95% | −39.18% |
| Average weekly turnover | 12.19% | 2.78% |

Return is slightly higher, but drawdown and turnover are worse. The annualized mean-return difference against equal weight is +0.66 points, 95% interval [−3.38, +4.56], Holm p = 1.000 within the corresponding 12-configuration family. There is no reliable evidence of beating equal weight. The 24 same-configuration comparisons of GRU against ML/MLP also do not confirm a positive mean-return advantage.

**What this slide can say: allocation is an important determinant of strategy performance, and the original backtest return alone does not evaluate a prediction model. But the improvement from a simple allocation does not prove the model has reliable alpha, and it certainly does not prove the original optimizer code is wrong.**

---

# 5  Pressing further: is the best combination just close to equal weight?

We ran holdings and active-return diagnostics on the one-year GRU + rank allocation.

| Metric | Original optimizer | Rank allocation | Score allocation |
| --- | --- | --- | --- |
| Capital-weight overlap with equal weight | 51.65% | 75.43% | 86.51% |
| Correlation of weekly returns with equal weight | 0.983 | 0.993 | 0.998 |
| Annualized tracking error | 6.24% | 3.45% | 2.06% |
| Average number of holdings | about 53 | 100 | 100 |

Overlap is the sum over stocks of the smaller of the two weights, and Active Share is 1 minus overlap. The rank portfolio's Active Share is 24.57%. Overlap is not "75% of the return comes from equal weight", nor does it mean holding exactly 75% of an equal-weight fund. Ignoring the caps and allocating in proportion to rank 1 to 100 produces about 75.25% overlap by itself, so part of the high similarity comes from the rule design.

## Where does the extra return actually come from?

The annualized mean-return difference against equal weight decomposes exactly and additively:

**sector allocation +1.052 points + within-sector selection +0.097 points − extra effective trading cost 0.488 points = net active return +0.662 points.**

This attribution takes the mean of weekly return differences and annualizes it; it is not a CAGR decomposition. In this configuration the extra gross return comes mainly from sector-weight differences, and the within-sector stock-weight differences contribute very little.

A diagnostic portfolio that keeps the GRU's weekly sector weights but is equal-weighted within sectors has CAGR 10.69% and Sharpe 0.442, slightly above the original portfolio's 10.46%/0.437, though the difference is not significant. It keeps the sector allocation, so it cannot be treated as a baseline with no model information at all.

Another control ran 1,000 random swaps of the full holding path within sectors, keeping weekly sector weights, the weight distribution and the target-weight changes, and recomputing the actual costs. The median Sharpe of the random controls is 0.430, and 40.4% of them are no lower than the real portfolio's 0.437. The pairing between real stocks and the signal does not look especially strong.

The random control tests only within-sector selection and not sector choice. And 40.4% is not a formal p-value corrected for the selection bias of the research. This is a diagnostic on a portfolio that was already picked out.

**What this slide can say: the best combination is highly correlated with equal weight, and its small extra return is mainly linked to sector tilts. A stable within-sector selection value has not yet been confirmed. A slightly higher overall Sharpe alone cannot declare the GRU a success.**

---

# 6  The 2020 split, weekly IC and the suggested order of presentation

## In which period does changing the allocation matter most?

Fix the one-year GRU predictions. The table shows after-cost Sharpe for each segment. There are 61 weeks before 2020 and only 46 weeks in the 2020 segment, both part of this project's test period.

| Allocation | Before 2020 | 2020 segment |
| --- | --- | --- |
| Original optimizer | 0.831 | −0.092 |
| Rank allocation | 0.712 | 0.326 |
| Score allocation | 0.683 | 0.331 |
| Equal weight | 0.648 | 0.329 |

The improvement shows mainly in the 2020 segment, where the simple allocations return to near equal-weight performance, while before 2020 they are actually below the original optimizer. It cannot be told as "better in every market state", nor does it prove that COVID caused a specific mechanism to fail. The training-length results also do not support "short history copes better with 2020": under the original optimizer the five-year GRU has a 2020-segment Sharpe of about 0.148, above about −0.092 for one and three years.

## How can weekly IC help the explanation?

The figure below is the 13-week rolling Rank IC from the team's main saved predictions, not a new one-year or EMA experiment. It is for watching how signal performance changes over time and does not prove that new parameters work. Weekly IC can only be computed once the corresponding future holding period has ended.

![13-week rolling Rank IC of the three main models; the vertical dashed line marks the start of 2020.](rolling_ic_comparison.png)

Equal weight has no cross-sectional predicted rank, so its IC is undefined and cannot be drawn as "equal-weight IC is always 0". The zero line in the figure only means no rank correlation. The zero line in the PPT 5/18 comes from "strategy NAV / equal-weight NAV − 1", so equal weight is always 0 relative to itself; that is a different quantity.

## Go question by question, not best result by best result

1. The original strategy is weak: is the training information too old? Change the history to 1/3/5 years: one-year GRU improves on three-year, but there is no uniform "shorter is better" pattern.
2. Does stressing recent data keep helping? Add EMA: no consistent improvement, so the recent-information hypothesis is not further confirmed.
3. Is the step from prediction to holdings a major influence? Fix the signal and change the allocation: ML, MLP and GRU all improve in point estimate, which says allocation needs its own evaluation.
4. Does the improvement show real stock-selection skill? Compare equal weight, holdings overlap, within-sector equal weight and random controls: the evidence is insufficient so far.

---

# 7  Text for the conclusion slide, and where the evidence comes from

## Suggested final conclusion

"We tested the model's predictions and the portfolio construction separately. Shortening the history to one year improved the GRU relative to the three-year window in this test period, but the five-year window and the EMA experiments showed no consistent preference for recent data. With predictions held fixed, a simple allocation affected backtest performance more than some of the training-parameter changes, and traditional ML and MLP benefited from it too. So the trading result under a single allocation rule cannot by itself judge model quality.

However, the best-performing combination is only slightly above equal weight and highly correlated with equal-weight returns. Its extra gross return comes mainly from sector allocation, and the within-sector selection and random controls gave no evidence of a stable advantage. The current results say portfolio construction deserves separate study, but they cannot confirm that the GRU has reliable, repeatable excess return, nor can they put the original strategy's weak performance entirely on the optimizer."

The original training pipeline separated training from test in time, but this round of analysis has already seen the test results, so it no longer counts as new independent confirmation.

## Likely follow-up questions and answer points

**Is one year the best?** For this GRU, one year is better on IC and on Sharpe under rank allocation. Under the original optimizer the five-year Sharpe is slightly higher. The best training setting depends on the metric and the allocation rule.

**Does ML/MLP not improving prove the GRU needs recent information more?** No. The Sharpe directions in the window experiment are a clue, but IC does not improve only for the GRU, and EMA does not support the expected pattern either. Proving a difference would require testing the model × time-weighting interaction and validating on unused samples.

**IC rose but return fell: is the optimizer wrong?** Not necessarily. The prediction target differs from the actual portfolio return, and IC ignores capital weights and costs. The three-year EMA also gets worse under a simple allocation, so nothing pins the problem on the optimizer alone.

**Why do simple allocations have larger drawdowns?** A simple allocation no longer targets covariance risk. In this sample its returns are closer to equal weight, and its 2020 maximum drawdown is also closer to equal weight. A high Sharpe does not mean every risk metric is better.

**What is the next validation step?** Fix a training and allocation scheme chosen in advance and test it on unused periods or in an outer rolling test. Keep same-model, same-allocation controls, and study sector-neutral or within-sector selection net returns separately. These notes do not treat undone work as an existing conclusion.

## Data, code and checks

These notes reuse completed experiments, with no new training and no new backtests. The main tables are generated automatically from saved CSVs, and results from the main original predictions are marked separately from the local training controls. The original experiments checked the stock universe, the 107 weekly dates, label maturity, holding caps, the fully-invested constraint, benchmark-path consistency and reproduction of the original optimizer.

Statistical tests use an 8-week block bootstrap with 2,000 draws and report item-by-item 95% intervals and the Holm correction of the corresponding comparison family. The intervals are not joint confidence intervals. No significant advantage does not prove the effect is zero, and a single positive point estimate is not enough to confirm an advantage. Multiple seeds do not add independent market samples, and limits such as survivorship bias and repeated use of the same test period remain.

Related files:

- Training history: `results_training_windows/REPORT.md`; `scripts/run_sensitivity_study.py`.
- EMA: `results_ema_training/combined_metrics.csv`; `scripts/run_ema_study.py`; `src/equity/models.py`.
- Allocation and combinations: `results_simple_allocation/performance.csv`, `results_combinations/all_in_one.csv`; `src/equity/simple_allocation.py`; `scripts/run_combination_study.py`.
- Weekly IC figure: `weekly_ic_main.png` and `weekly_rank_ic_main.csv` in this folder, computed from the saved main predictions.
