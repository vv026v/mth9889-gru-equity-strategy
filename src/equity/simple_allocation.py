"""Simple long-only score allocations, with the original stock/sector caps.

These rules contain no expected-return calibration, covariance objective, or fitted
hyperparameters. Caps are imposed by proportional water filling. Mathematically the
result is the minimum-relative-entropy projection of the positive raw weights onto
the stock/sector capped simplex. It is not an unconstrained score strategy compared
unfairly with the constrained mean-variance baseline.
"""
import numpy as np
from scipy.stats import rankdata
from .signals import standardize_scores
from .portfolio import check_caps


def capped_proportions(raw, sectors, config):
    raw = np.asarray(raw, dtype=float)
    sectors = np.asarray(sectors)
    if raw.ndim != 1 or len(raw) != len(sectors) or len(raw) == 0:
        raise ValueError("Weights and sectors must be nonempty aligned vectors")
    if not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("Raw proportions must be strictly positive and finite")
    stock_cap, sector_cap = config.max_weight, config.sector_cap
    groups = [np.flatnonzero(sectors == s) for s in sorted(set(sectors))]
    capacity = sum(min(len(g) * stock_cap, sector_cap) for g in groups)
    if capacity < 1 - 1e-10:
        raise ValueError("Infeasible stock/sector caps")
    # Multiplying all raw scores by a positive constant must not change weights.
    raw = raw / raw.max()

    def total(scale):
        at_stock_cap = np.minimum(scale * raw, stock_cap)
        return sum(min(float(at_stock_cap[g].sum()), sector_cap) for g in groups)

    lo, hi = 0.0, 1.0
    while total(hi) < 1 - 1e-12:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if total(mid) < 1:
            lo = mid
        else:
            hi = mid
    scale = hi
    w = np.minimum(scale * raw, stock_cap)
    for g in groups:
        if w[g].sum() > sector_cap:
            low, high = 0.0, scale
            for _ in range(80):
                mid = (low + high) / 2
                if np.minimum(mid * raw[g], stock_cap).sum() < sector_cap:
                    low = mid
                else:
                    high = mid
            w[g] = np.minimum(high * raw[g], stock_cap)
    if not np.isclose(w.sum(), 1.0, atol=1e-9) or (w < 0).any():
        raise AssertionError("Capped proportional allocation is not fully invested")
    check_caps(w, sectors, config)
    return w


def rank_proportional(scores, sectors, config):
    """Lowest score has rank 1, highest rank N; ties get their average rank."""
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    return capped_proportions(rankdata(scores, method="average"), sectors, config)


def shifted_score_proportional(scores, sectors, config):
    """Raw weight = clip(cross-sectional z-score, -3, 3) + 3.01.

    The score transformation is shared with the original optimizer; adding 3.01
    ensures all names have positive weight before caps, without a test-selected
    temperature or a potentially infeasible positive-score-only portfolio.
    """
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    return capped_proportions(standardize_scores(scores) + 3.01, sectors, config)


RULES = {"rank_proportional": rank_proportional,
         "shifted_score_proportional": shifted_score_proportional}
