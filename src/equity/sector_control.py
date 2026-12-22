"""Diagnostic control that preserves sector allocation and removes stock tilts."""
import numpy as np


def equal_within_sectors(weights, sectors):
    """Equalize each sector's weights on each date, preserving its total weight.

    Columns must share the same ticker order as ``sectors``. The fixed universe
    includes every stock in a sector, including names with an original zero
    weight. This is a diagnostic of within-sector tilts, not of sector selection.
    """
    weights = np.asarray(weights, dtype=float)
    sectors = np.asarray(sectors)
    if weights.ndim != 2 or 0 in weights.shape:
        raise ValueError("Expected a nonempty dates-by-stocks weight matrix")
    if sectors.ndim != 1 or len(sectors) != weights.shape[1]:
        raise ValueError("Sector labels must align with the weight columns")
    if not all(isinstance(s, str) and s.strip() for s in sectors):
        raise ValueError("Sector labels must be nonempty strings")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be finite and nonnegative")
    control = np.empty_like(weights)
    for sector in np.unique(sectors):
        mask = sectors == sector
        control[:, mask] = weights[:, mask].sum(axis=1)[:, None] / mask.sum()
    return control
