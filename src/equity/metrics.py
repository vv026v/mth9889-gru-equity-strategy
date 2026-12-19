import numpy as np


def performance(returns, rf, turnover=None):
    """Weekly net returns -> annualized metrics.

    Win Rate is the share of weeks that beat cash (excess return > 0).
    Pass *rebalancing* turnover (NaN for the initial build week) so the
    average is not inflated by the 100% buy-in and final liquidation; those
    trades are still charged in the returns.
    """
    r, rf = np.asarray(returns, dtype=float), np.asarray(rf, dtype=float)
    wealth = np.r_[1.0, np.cumprod(1 + r)]
    cagr = wealth[-1] ** (52 / len(r)) - 1
    excess = r - rf
    vol = np.std(r, ddof=1) * np.sqrt(52)
    sd = np.std(excess, ddof=1)
    downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
    drawdown = wealth / np.maximum.accumulate(wealth) - 1
    mdd = drawdown.min()
    t = np.asarray(turnover, dtype=float) if turnover is not None else np.array([0.0])
    return {"CAGR": cagr, "Sharpe": np.mean(excess) / sd * np.sqrt(52) if sd else np.nan,
            "Sortino": np.mean(excess) / downside * np.sqrt(52) if downside else np.nan,
            "Max Drawdown": mdd, "Calmar": cagr / abs(mdd) if mdd else np.nan,
            "Win Rate": np.mean(excess > 0),
            "Avg Turnover": np.nanmean(t) if np.isfinite(t).any() else 0.0,
            "Annual Volatility": vol, "Total Return": wealth[-1] - 1, "Weeks": len(r)}


def block_indices(n, block, rng):
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    return np.concatenate([(s + np.arange(block)) % n for s in starts])[:n]


def paired_bootstrap(candidate, baseline, rf, samples=2000, block=8, seed=42):
    """Paired circular blocks preserve local dependence and common market shocks.

    CI is a percentile block-bootstrap interval; the return-mean p-value uses
    centered differences under the null. Neither establishes economic causality.
    """
    a, b, rf = map(np.asarray, (candidate, baseline, rf))
    rng = np.random.default_rng(seed)
    mean_diffs, sharpe_diffs, null_means = [], [], []
    diff = a - b
    centered = diff - diff.mean()
    for _ in range(samples):
        ids = block_indices(len(a), block, rng)
        mean_diffs.append(diff[ids].mean() * 52)
        null_means.append(centered[ids].mean())
        sharpe_diffs.append(performance(a[ids], rf[ids])["Sharpe"] -
                            performance(b[ids], rf[ids])["Sharpe"])
    return {"annual_mean_difference": diff.mean() * 52,
            "mean_ci_low": np.quantile(mean_diffs, .025), "mean_ci_high": np.quantile(mean_diffs, .975),
            "sharpe_difference": performance(a, rf)["Sharpe"] - performance(b, rf)["Sharpe"],
            "sharpe_ci_low": np.nanquantile(sharpe_diffs, .025),
            "sharpe_ci_high": np.nanquantile(sharpe_diffs, .975),
            "tracking_error": np.std(diff, ddof=1) * np.sqrt(52),
            "mean_p_value": (1 + np.sum(np.abs(null_means) >= abs(diff.mean()))) / (samples + 1),
            "block_weeks": block, "bootstrap_samples": samples}


def holm_adjust(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out
