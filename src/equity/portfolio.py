"""Annualized mean-variance portfolios with full-universe drift and cost accounting."""
import numpy as np
import cvxpy as cp
from sklearn.covariance import LedoitWolf


def covariance_annual(returns):
    """Input is weekly returns, never prices. Output is annualized covariance."""
    a = np.asarray(returns, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Missing returns in active covariance universe")
    return LedoitWolf().fit(a).covariance_ * 52 + np.eye(a.shape[1]) * 1e-8


def standardize_scores(scores):
    a = np.asarray(scores, dtype=float)
    sd = np.nanstd(a)
    if not np.isfinite(sd) or sd < 1e-10:
        return np.zeros_like(a)
    return np.clip((a - np.nanmean(a)) / sd, -3, 3)


def optimize(scores, covariance, sectors, residual_scale, config):
    n = len(scores)
    if n * config.max_weight < 1 - 1e-8:
        raise ValueError("Insufficient eligible names for the position cap")
    mu = standardize_scores(scores) * residual_scale * 52
    w = cp.Variable(n)
    constraints = [w >= 0, w <= config.max_weight, cp.sum(w) == 1]
    for sector in sorted(set(sectors)):
        ids = np.flatnonzero(np.asarray(sectors) == sector)
        constraints.append(cp.sum(w[ids]) <= config.sector_cap)
    objective = cp.Maximize(mu @ w - config.risk_aversion / 2 *
                            cp.quad_form(w, cp.psd_wrap(covariance)) -
                            config.l2_penalty * cp.sum_squares(w))
    problem = cp.Problem(objective, constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-8, tol_feas=1e-8)
    if problem.status not in ("optimal", "optimal_inaccurate") or w.value is None:
        raise RuntimeError(f"Portfolio optimization failed: {problem.status}")
    weights = np.maximum(np.asarray(w.value), 0)
    weights /= weights.sum()
    if weights.max() > config.max_weight + 1e-6:
        raise AssertionError("Position cap violated")
    for sector in set(sectors):
        if weights[np.asarray(sectors) == sector].sum() > config.sector_cap + 1e-6:
            raise AssertionError("Sector cap violated")
    return weights


def portfolio_step(previous_drifted, target, realized, rf, cost_bps, terminal=False):
    """All arrays share the full fixed universe, so liquidations cannot disappear."""
    if np.any((target > 1e-8) & ~np.isfinite(realized)):
        raise ValueError("A held stock has no execution-to-execution return; investigate data")
    turnover = float(np.abs(target - previous_drifted).sum())
    cost = turnover * cost_bps / 10000
    invested = target.sum()
    gross = float(np.nansum(target * realized) + (1 - invested) * rf)
    net = (1 - cost) * (1 + gross) - 1
    # Proportional costs do not alter relative post-return risky weights.
    drifted = target * (1 + np.nan_to_num(realized)) / (1 + gross)
    if terminal:
        exit_turnover = float(drifted.sum())
        net = (1 + net) * (1 - exit_turnover * cost_bps / 10000) - 1
        turnover += exit_turnover
        cost += exit_turnover * cost_bps / 10000
        drifted = np.zeros_like(target)
    return net, gross, turnover, cost, drifted
