**Complete walkthrough of the team's main line, as of main commit 057b532**

This document explains only the work already on the team's GitHub main line. It does not include the 1/3/5-year training windows, simple allocation or time-exponential weighting experiments added on vv_tmp. Checked on 2026-12-22.

Main line: [main 057b532](https://github.com/vv026v/mth9889-gru-equity-strategy/tree/057b532dca0d88cbf23c5463dbdc16099ae73a44).

**1. What the assignment actually asks for**

The instructor provides a systematic equity strategy: process stock and FF5 data, build features, train traditional machine-learning models to predict alpha, feed the predictions into a portfolio optimizer, and run a rolling backtest with trading costs. The task is to improve at least one part with deep learning and to compare rigorously whether it helps.

It does not require making money or beating a benchmark. Grading also values no look-ahead bias, valid controls, ablations, a discussion of overfitting and reproducible code. We chose two routes: a GRU to improve return prediction, and a conditional autoencoder to improve risk estimation.

**2. Who added what**

The Git history shows that the early repository already had the data, labels, rolling training and the GRU backtest. Hongjun Ding committed the v2 design and results on December 18, adding the alpha scale, the no-signal benchmarks, the training loss, ensembling and diagnostics; on December 21 he committed the analysis explaining "why temporal structure and nonlinearity did not help significantly" (2c51418). Rose Lin / liny-r committed the GRU ablations and the conditional autoencoder risk model on December 21 (9c75b2d), followed by the slides, the factor-number and position-cap tests and the speaker split (057b532). All of this has been merged into main.

This is commit attribution, not proof of who independently authored each line of code. The repository discloses the use of AI assistance.

**3. How the whole system fits together**

At each Friday close: build features from the data known at that moment, and the alpha model gives every stock a score; at the same time the risk model estimates the covariance between stocks. The optimizer gets both "which stocks look good" and "which stocks will move together", and decides the positions; they are executed at the next trading day's close, held to the next execution date, with returns and trading costs counted.

Alpha and risk are two kinds of input to the optimizer. It is not that the GRU predicts first and the GRU scores are then fed into the autoencoder, and the autoencoder does not replace the GRU. The main alpha comparison holds the Ledoit-Wolf risk model fixed; the risk extension holds the saved alpha scores fixed and replaces the covariance.

**4. Data and stock universe**

We use the course-provided adjusted prices, volumes and sectors, and daily Fama-French five-factor data. The 100 stocks are selected by 2013 average share volume, requiring at least 180 price records in the formation period, and then the universe is frozen. The 100 are not re-selected every year, and are not selected by test-period performance.

The evaluation covers 107 weekly holding periods: first execution on 2018-11-05, final liquidation on 2020-11-23. The universe is the given set of constituents, not full point-in-time historical constituents, so survivorship bias is not removed; the sector labels are also static. There is a separate robustness experiment that selects stocks by 2013 dollar volume.

**5. What exactly is predicted**

At time t, estimate each stock's FF5 exposure betas from the past 52 weeks. After the next holding period ends, compute:

`residual return = actual holding-period return - risk-free return - (beta at time t) x (actual FF5 factor returns over the holding period)`.

Then standardize the residual returns of the 100 stocks within the same week, and use them as the supervised-learning label. The target is a ranking: who does relatively better after removing what these factors explain. It is neither predicting price nor fitting a known past alpha back as it was.

Future factor returns are used only to compute labels after the fact; they are not model inputs. Only labels whose holding period has ended may enter training. The model scores correspond to the residual target, but the real backtest holds long stock positions and **does no additional FF5-neutral hedging**, so portfolio returns are still affected by market, sector and style.

**6. What the inputs are and how the models differ**

There are 21 weekly features: 4 momentum (4/12/26/52 weeks), 2 reversal (1/2 weeks), 4 volatility-related, 6 technical indicators and 5 FF5 betas. The technical indicators include return autocorrelation, RSI, Bollinger bands, MACD and distance to moving averages; the windows in their names are weeks, not days. Features are standardized across stocks within the week.

| Model | Input and method | Purpose of the comparison |
|---|---|---|
| ML ensemble | Current 21 features; average of standardized scores from ElasticNet, random forest and XGBoost | The original traditional ML baseline |
| MLP | Current 21 features -> 16 ReLU units -> score; 3-seed ensemble | Checks how a small feed-forward network does |
| GRU | 12 consecutive weeks with 21 features each -> 16-dimensional hidden state -> dropout and linear output; 3 seeds | Checks whether explicit sequence processing adds value |
| GRU+ML | Mix of the two standardized scores | Checks whether the information is complementary |

The GRU updates a memory state week by week and learns which past information to keep. It is not a simple average of 12 weeks. The MLP only takes the current row, but that row already holds historical summaries such as 52-week momentum, so it cannot be said that the MLP uses no history at all. The tree models in traditional ML are also nonlinear, so ML -> MLP cannot be described as "adding nonlinearity for the first time". The GRU and the MLP have different numbers of parameters, so the comparison is also not a strict causal experiment that changes only memory with all other capacity equal.

**7. How training and validation avoid peeking at the future**

The model is retrained every 13 weeks, 9 times in all. Each time it takes the latest 156 weeks of mature labels; the last 26 weeks are used for validation, with a purge between training and validation based on label end dates, usually leaving 129 weeks for the first fit. After the number of epochs or the ElasticNet penalty is chosen, the model is refit on all 156 weeks of mature labels and then frozen for 13 weeks. New data still enters predictions and rebalancing every week.

The MLP/GRU use a within-date correlation loss: for each week, compute the Pearson correlation between the stock predictions and the labels, average over weeks, and maximize it. Validation also uses Pearson correlation to choose the number of epochs. The rank IC finally reported is the Spearman rank correlation; the two are different statistics. ElasticNet chooses its penalty by validation rank IC. The networks use at most 20 epochs, patience of 4, fixed seeds 42/7/2026, dropout, AdamW regularization and gradient clipping.

The 156-week training window, the 12-week GRU input, the 52-week FF5 and risk estimation, the 26-week validation, the 13-week refit and the roughly 1-week holding period are different concepts.

**8. What the two rounds of fixes repaired**

The first round concerned the course pipeline, and the slides record three kinds of problems: the prediction target was a rolling alpha known in the past rather than a future return; the covariance interface treated returns as prices, so the Ledoit-Wolf estimate failed; and turnover omitted stocks that were fully sold. These were changed to a future holding-period residual label, the correct return covariance, and trading-cost accounting over the full universe with weight drift. It was also made explicit that a Friday signal trades at the next close, to prevent trading on the same closing price without delay.

The second round concerned our own v1: if the raw standardized scores were used directly as return scale, the implied annualized alpha was huge and the optimizer simply bought stocks up to the 2% cap in score order. v2 calibrates alpha with a fixed prior IC = 0.05 so that the risk term actually matters; adds the equal-weight and zero-alpha minimum-variance benchmarks; fixes ElasticNet constant predictions and the undefined-IC statistics; changes the networks from MSE to the correlation loss; changes single seeds to 3 seeds; retrains on the full mature window after selection; and corrects the win-rate and average-turnover definitions.

The 0.05 here is a scale assumption fixed before the run; it is not the test-result IC of 0.0193, and the test-period IC was not back-filled into training. The aim of the fixes is a reasonable comparison, not a guaranteed higher Sharpe. v2 was designed after seeing the v1 test results, so the limitation of reusing the test period remains.

**9. How scores become stock positions**

Scores are first standardized within the week and clipped to +/-3, then converted to an expected-return scale: `annualized alpha = 0.05 x historical weekly residual volatility scale x standardized score x 52`.

The optimizer maximizes "expected return - risk penalty - concentration penalty", subject to full investment, long-only, at most 2% per stock and at most 25% per sector. The risk covariance defaults to the Ledoit-Wolf estimate over the latest 52 weeks of returns. The implementation solves the convex problem with CVXPY.

Because the portfolio is fully invested with at most 2% each, at least 50 stocks must be held; the learned models actually hold about 53. This constraint limits concentration but does not force every risk model to hold the same stocks, so one cannot conclude the risk model is useless merely because the number of holdings is similar.

The trading cost is 10 bps per unit of traded amount, computed from the sum of absolute buy and sell weight changes; the previous period's weights are first drifted with stock price moves and then compared with the new weights. The initial build and the final liquidation are both charged, while the average rebalancing turnover statistic does not let these two special trading weeks mechanically raise the mean.

**10. Which benchmarks are real benchmarks**

The ML ensemble answers "is it better than the original prediction model?"; equal weight over the same 100 stocks answers "is it better than predicting nothing and simply diversifying?"; zero-alpha minimum variance keeps the optimizer and the risk model and only sets the predicted returns to zero, answering "is the prediction signal really useful?". The FF market return is listed as background reference, but its universe, weights and trading implementation are not identical to this strategy's, so it cannot be treated as a pure model comparison.

**11. What the main results say**

| Strategy | CAGR | Sharpe | Max drawdown | Mean rank IC |
|---|---:|---:|---:|---:|
| ML ensemble | 1.39% | 0.131 | -40.15% | 0.0333 |
| MLP, 3 seeds | 2.66% | 0.176 | -37.60% | 0.0336 |
| GRU, 3 seeds | 3.46% | 0.205 | -35.84% | 0.0193 |
| GRU+ML | 1.39% | 0.126 | -37.89% | 0.0282 |
| Stock equal weight | 9.93% | 0.422 | -39.18% | n/a |
| Zero-alpha minimum variance | 7.11% | 0.355 | -32.10% | n/a |
| FF market reference | 17.45% | 0.703 | -33.86% | n/a |

The GRU has the highest Sharpe point estimate among the learned models, but a lower IC; the MLP shows no reliable advantage; the blend shows no improvement from complementarity either. All learned strategies trail equal weight and zero-alpha minimum variance on Sharpe. "Beating a weaker ML baseline" must not be presented as "found a valuable stock-picking strategy".

Paired 8-week block bootstrap, 2,000 draws: the GRU's annualized mean return difference over ML is about +1.66 percentage points, 95% interval [-3.06, +7.14] percentage points, Holm p = 1. This is a mean difference, not a CAGR difference; the Sharpe difference is reported with its own interval. Statistical insignificance means insufficient evidence; it does not prove the two strategies are the same or that the GRU is useless in every market.

**12. Before and after 2020, robustness and attribution**

Before 2020 (here only November 2018 to the end of 2019) the GRU Sharpe is about 0.65 and equal weight about 0.65; in the 2020 test segment the GRU is about -0.07 and equal weight +0.33. The 2020 Sharpe of every learned strategy is negative. But one cannot say it "worked all along before 2020", and this split alone does not prove the pandemic caused the model's failure.

The main line has already done these checks:

| Check | Method | Observation |
|---|---|---|
| GRU input length | 4/12/26 weeks, seed 42 | Sharpe about 0.249/0.255/0.264; IC about 0.020/0.021/0.019; no stable relationship with length |
| Random seed | Three seeds of the 12-week GRU | Sharpe about 0.255/0.161/0.187; the seed effect is not negligible |
| Alpha scale | Prior IC 0.02/0.05/0.10 and the old scale | The allocation rule clearly affects results; do not pick whichever scores highest on the test |
| Costs | 0/10/25/50 bps | The higher the cost, the weaker the learned strategies; even zero cost does not close the gap to equal weight |
| Universe | Share volume changed to dollar volume | GRU Sharpe about 0.144, ML about 0.194; the ordering of the original models is unstable |
| Training and allocation attribution | Old/new scores x old/new optimizer, cross backtest | Changing only the allocation for the same scores is enough to change the Sharpe; the change before and after the fixes cannot all be credited to the model |

These are the team's existing checks and do not include the new training-history-length experiment we proposed.

**13. What the ablations actually did**

An ablation changes one component of the full model at a time. Rose's set uses 5 seeds per configuration, not the 3 seeds of the main table.

| Variant | Operation | Question it answers |
|---|---|---|
| drop_momentum | Remove the 4 momentum features | Does multi-horizon momentum help? |
| drop_reversal | Remove the 2 reversal features | Does short-term reversal help? |
| drop_volatility | Remove the 4 volatility features | Does risk-state information help? |
| drop_technical | Remove the 6 technical indicators | Do technical indicators give information or noise? |
| drop_factor_betas | Remove the 5 FF5 betas | Does style-exposure information help? |
| mse_loss | Change the correlation loss and validation back to MSE | Is there empirical improvement from the new training objective? |
| no_refit | Skip the post-selection refit on the full window | Does including the latest validation-period data help? |
| permuted_labels | Shuffle the training and validation labels across stocks each week | Does the true link between features and returns have measurable value? |

Shuffling labels keeps each week's return distribution and destroys only the link "this stock's features correspond to its own return"; out of sample it is still scored on the true labels. In addition, 20 independent sets of random scores go through the same optimizer, to see how high a Sharpe can appear with no stock-picking information. Random scores are not trained and are not another GRU.

The full 5-seed GRU has a mean IC of 0.0196 and the shuffled-label model 0.0146; the difference cannot be reliably distinguished. Dropping the FF5 betas gives an IC of about 0.0071; dropping the technical indicators about 0.0300; MSE about 0.0329; this ordering gives no reliable evidence of "which is surely better". Without refitting the IC falls, but it is still not significant after multiple comparisons.

The full 5-seed GRU Sharpe is 0.122; the random portfolios have a mean of 0.131 and a range of about 0.025 to 0.276, and 45% of the 20 exceed it. The raw p-value of the return test for dropping the technical indicators is about 0.009, and about 0.07 after Holm, which does not reach 5%. So the main conclusion is "this sample is not enough to confirm component value or GRU skill", not "all features have been proven useless". The 0.205 in the main table and the 0.122 here come from different sets of seeds and should not be treated as a contradiction within one result.

**14. Why the diagnostics show no clear improvement**

The diagnostics Hongjun added did not retrain models; they measure the data and the existing results: the signal is weak, the features already summarize history, the relationships are unstable, and the statistical power is limited.

The median week-to-week rank correlation of the features is about 0.95, so the 12 consecutive weeks the GRU sees are mostly similar historical summaries. Of the 6 strongest historical features, 5 change IC sign in 2020; this is a clue to a changing regime, but short-period IC is itself noisy, and they cannot be taken one by one as established structural breaks.

The GRU and ML holdings overlap by about 78%, and their weekly returns have a correlation of 0.992. Most holdings and the market exposure are shared, so the final return differences are small. The report estimates that, if the observed advantage and volatility stayed unchanged, about 17 years would be needed to reach t of about 2; this is a sample-size estimate under fixed assumptions, not a statement that waiting 17 years would make it work.

One point needs careful interpretation: the diagnostics and slides state rank IC squared of about 0.1% as a return R-squared. The square of a Spearman rank correlation cannot be used directly as the R-squared of a raw-return regression. Say only "the mean rank IC is about 0.03, a very weak ranking signal", and do not claim to have rigorously explained 0.1% of return variance. The statement in the report that "only one feature is significant in each training" should also be narrowed: the statistic is for the 3-year window before the first test period, not verified for each of the 9 refits.

**15. What the autoencoder risk model really does**

Stocks rise and fall together, so one cannot look only at each stock's own volatility. The original method estimates the 100 x 100 covariance directly with Ledoit-Wolf; the new method describes the common movement with a few latent factors.

Each stock's 21 features plus a constant go through a shared beta network, which outputs K latent factor exposures B. The factor returns of the historical weeks come from characteristic-managed portfolios and a linear factor layer. In training, "exposure x factor return" must reconstruct realized returns, minimizing the error. This structure is a conditional autoencoder factor model; it is not the covariance matrix compressed like an image, and it is not a VAE; the latent factors are not the FF5.

At allocation time, the current features give B_t, the past 52 weeks of factor returns estimate Sigma_f, the reconstruction residuals estimate the diagonal specific risk D, and they combine as `Sigma_t = B_t Sigma_f B_t' + D`. Future factor returns that are unknown at the time are never fed to the optimizer. A test that modifies future returns without changing the current covariance checks this.

The comparison covers sample, Ledoit-Wolf, PCA (K = 3/5), linear CA (K = 3/5) and the deep CA with one 16-unit ReLU layer (K = 3/5). The linear CA is also a learned factor structure, only with no hidden layer in the beta map. The risk model has its own training process: 156 weeks of history, the last 26 for validation, refit every 13 weeks; unlike the alpha model, it is not refit on all the validation data after selection, so the two training procedures must not be fully conflated.

A missing constant term was found once: cross-sectionally standardized features can hardly represent the market-wide movement shared by all stocks, so common risk was wrongly treated as diversifiable residual. The constant was added so that the exposure network can express this common component.

**16. Risk-model results and supplementary experiments**

| Metric | Ledoit-Wolf | linear CA, K=5 | Meaning |
|---|---:|---:|---|
| Out-of-sample mean Gaussian log-likelihood per stock | 1.716 | 1.869 | The new model scores higher on the joint return-risk structure |
| Realized annualized volatility of the minimum-variance portfolio | 22.7% | 23.4% | It did not get lower |
| Mean predicted volatility | 15.0% | 18.1% | Less underestimation of risk |
| Realized / predicted volatility | 1.51 | 1.30 | Closer to 1, but still underestimated |
| Average turnover of the minimum-variance portfolio | about 8% | about 24% | Trades more often, with higher cost |

With the alpha fixed and the risk model replaced, no portfolio's mean return improvement passes the Holm test against Ledoit-Wolf, with a smallest adjusted p of about 0.55. Here "better risk forecast" means a better covariance / distribution score, **not a more accurate prediction of stock return direction, and not necessarily a more profitable portfolio**. The linear CA usually has a higher likelihood than the deep CA, so the extra nonlinearity shows no advantage; the advantage over PCA is also weaker than over Ledoit-Wolf, and the ordinary t-test does not fully handle serial correlation and repeated comparisons.

Why did the improved risk score not turn into a trading advantage? The strict position cap, the shared universe and the existing risk constraints limit how much the allocation can change, and the CA turns over more. These are explanations with supporting evidence, not a completed single-cause proof.

Further, loosening the per-stock cap to 4%/5% raises the GRU's Sharpe under Ledoit-Wolf from 0.205 to 0.279/0.390, still below equal weight at 0.422; the statistical advantage remains unreliable. The differences between risk models grow, which shows that the constraints do affect how much room the models have. K = 7 was also run: the likelihood rises only slightly relative to K = 5, and the portfolio improvement is still not significant.

**17. How the slides carry the story**

The PDF has 24 pages: the first 13 are the main talk and the last 11 are backup. The first two pages are not numbered, so the printed footer on the actual page 3 is 1. The current split is Luwei on 1-2, Hongjun on 3-5, Hao on 6-8 and Yueqi on 9-13 (including the conclusions).

| Actual page | Content | What the audience should understand |
|---|---|---|
| 1 | Title and question | Does deep learning improve a systematic equity strategy? |
| 2 | Short answer | No reliable trading improvement; three pieces of evidence: equal weight, ablations, risk scores |
| 3 | Data, timing, pipeline and fixed conditions | All models are evaluated in the same comparable framework |
| 4 | ML, MLP, GRU | Why there is a feed-forward-network control and a sequence network |
| 5 | Two rounds of fixes | Evaluation and allocation had to be fixed before discussing deep learning |
| 6 | Main results table | The GRU is only the highest Sharpe among learned models and still loses to the no-signal benchmarks |
| 7 | Performance relative to equal weight | The 2020 segment contributed a clear shortfall |
| 8 | Confidence intervals and significance | A point-estimate ordering is not a reliable advantage |
| 9 | Ablations and shuffled labels | The GRU cannot yet be reliably distinguished from an information-free control |
| 10 | Signal, redundancy, change and power | Diagnostics explain why there may be no improvement |
| 11 | CA risk method | What changes is the covariance estimate, not the stock-picking model |
| 12 | Risk score and portfolio performance | A better forecast of the risk structure is not better trading performance |
| 13 | Conclusions and limits | Good benchmarks, controls and uncertainty matter more than picking the highest Sharpe |
| 14 | Equity curves | The full path of the main result |
| 15 | GRU structure diagram | How a sequence produces one score |
| 16 | IC, seeds, 4/12/26 weeks | Prediction quality and the Sharpe ordering differ |
| 17 | Universe, alpha scale, costs | Robustness checks of the conclusion |
| 18 | Single-stock cap 4%/5% | Loosening the constraint widens the room for risk models, still no reliable advantage |
| 19 | Limits and next steps | Short sample, survivorship and repeated use of the test period |
| 20 | Full risk-model table | Details of likelihood, risk calibration and Sharpe |
| 21 | Random-score Sharpe distribution | A model that cannot pick stocks can still get a positive Sharpe by luck |
| 22 | Full ablation numbers | IC and portfolio returns do not necessarily move together |
| 23 | Feature IC sign changes | Evidence that relationships were unstable in the test period |
| 24 | Feature persistence and power | Extra history is redundant, and small differences are hard to measure |

**18. How to state the conclusion accurately**

"In a unified rolling backtest we tested two deep-learning enhancements: a GRU to predict residual returns, and a conditional autoencoder to estimate the covariance. The GRU had the highest Sharpe among the main learned models, but its IC is weak, its advantage is not significant, and it trails equal weight and zero-alpha minimum variance. The ablations and the no-information control could not confirm any extra value from the sequence model. The autoencoder improved the out-of-sample score and the risk calibration of the covariance, but did not improve after-cost portfolio performance. The conclusion applies to this set of features, this universe, these constraints and this 107-week test; it does not prove that deep learning is generally ineffective."

Do not say a stable alpha was found; do not say the random control proves the model has absolutely no information; do not say a better likelihood is a better return forecast; do not mix 3-seed, 5-seed and old-version results in one comparison; and do not describe a synthetic positive control, raw daily sequences and a longer point-in-time universe, which have not been done, as completed.

Corresponding evidence: [main experiment report](https://github.com/vv026v/mth9889-gru-equity-strategy/blob/057b532dca0d88cbf23c5463dbdc16099ae73a44/results/REPORT.md), [ablation and risk report](https://github.com/vv026v/mth9889-gru-equity-strategy/blob/057b532dca0d88cbf23c5463dbdc16099ae73a44/results_rose/REPORT.md), [diagnostics report](https://github.com/vv026v/mth9889-gru-equity-strategy/blob/057b532dca0d88cbf23c5463dbdc16099ae73a44/results_diagnostics/REPORT.md), [slide source and script](https://github.com/vv026v/mth9889-gru-equity-strategy/blob/057b532dca0d88cbf23c5463dbdc16099ae73a44/slides/body.tex).
