"""Annualized mean-variance portfolios with full-universe drift and cost accounting."""
import numpy as np
import cvxpy as cp
from sklearn.covariance import LedoitWolf
from .signals import standardize_scores  # noqa: F401  (re-exported for callers)

_UNSET = object()


def covariance_annual(returns):
    """Input is weekly returns, never prices. Output is annualized covariance."""
    a = np.asarray(returns, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Missing returns in active covariance universe")
    return LedoitWolf().fit(a).covariance_ * 52 + np.eye(a.shape[1]) * 1e-8


def expected_alpha(scores, residual_scale, alpha_ic):
    """Annualized expected residual return implied by a ranking score.

    Grinold-Kahn: alpha = IC x residual volatility x z-score. With alpha_ic=None
    the IC factor is omitted (v1). A one-sigma score then implies ~150%/yr of
    alpha, so the risk term is negligible and the optimizer just fills the
    position caps with the top-ranked names.
    """
    z = standardize_scores(scores)
    ic = 1.0 if alpha_ic is None else alpha_ic
    return z * ic * residual_scale * 52


def optimize(scores, covariance, sectors, residual_scale, config, alpha_ic=_UNSET):
    n = len(scores)
    if n * config.max_weight < 1 - 1e-8:
        raise ValueError("Insufficient eligible names for the position cap")
    ic = config.alpha_ic if alpha_ic is _UNSET else alpha_ic
    mu = expected_alpha(scores, residual_scale, ic)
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
    check_caps(weights, sectors, config)
    return weights


def equal_weight(sectors, config):
    """1/N over the eligible names: the naive-diversification benchmark."""
    weights = np.full(len(sectors), 1 / len(sectors))
    check_caps(weights, sectors, config)
    return weights


def check_caps(weights, sectors, config):
    if weights.max() > config.max_weight + 1e-6:
        raise AssertionError("Position cap violated")
    for sector in set(sectors):
        if weights[np.asarray(sectors) == sector].sum() > config.sector_cap + 1e-6:
            raise AssertionError("Sector cap violated")


def weight_profile(weights, max_weight):
    """How constrained a long-only portfolio is: share of names at 0, at the
    cap, in between, and the effective number of holdings 1/sum(w^2)."""
    w = np.asarray(weights)
    at_cap = w > max_weight - 1e-4
    zero = w < 1e-6
    return {"at_cap": at_cap.mean(), "zero": zero.mean(),
            "interior": (~at_cap & ~zero).mean(), "names_held": int((~zero).sum()),
            "effective_n": 1 / np.sum(w ** 2)}


def portfolio_step(previous_drifted, target, realized, rf, cost_bps, terminal=False):
    """All arrays share the full fixed universe, so liquidations cannot disappear.

    Returns net, gross, total turnover (incl. any terminal liquidation),
    cost fraction, post-return drifted weights and the terminal exit turnover.
    """
    if np.any((target > 1e-8) & ~np.isfinite(realized)):
        raise ValueError("A held stock has no execution-to-execution return; investigate data")
    turnover = float(np.abs(target - previous_drifted).sum())
    cost = turnover * cost_bps / 10000
    invested = target.sum()
    gross = float(np.nansum(target * realized) + (1 - invested) * rf)
    net = (1 - cost) * (1 + gross) - 1
    # Proportional costs do not alter relative post-return risky weights.
    drifted = target * (1 + np.nan_to_num(realized)) / (1 + gross)
    exit_turnover = 0.0
    if terminal:
        exit_turnover = float(drifted.sum())
        net = (1 + net) * (1 - exit_turnover * cost_bps / 10000) - 1
        turnover += exit_turnover
        cost += exit_turnover * cost_bps / 10000
        drifted = np.zeros_like(target)
    return net, gross, turnover, cost, drifted, exit_turnover
