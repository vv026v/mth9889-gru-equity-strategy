import numpy as np
import pytest
from equity.sector_control import equal_within_sectors


def test_preserves_sector_allocation_with_unequal_interleaved_sector_sizes():
    sectors = np.array(["A", "B", "A", "B", "A"])
    weights = np.array([[.4, .05, .2, .15, .2], [.1, .2, .1, .5, .1]])
    original = weights.copy()
    controlled = equal_within_sectors(weights, sectors)
    expected = np.array([[.8 / 3, .1, .8 / 3, .1, .8 / 3], [.1, .35, .1, .35, .1]])
    np.testing.assert_allclose(controlled, expected)
    np.testing.assert_array_equal(weights, original)
    np.testing.assert_allclose(controlled.sum(axis=1), weights.sum(axis=1))
    np.testing.assert_allclose(equal_within_sectors(controlled, sectors), controlled)
    order = np.array([4, 2, 0, 3, 1])
    np.testing.assert_allclose(equal_within_sectors(weights[:, order], sectors[order]),
                               controlled[:, order])


def test_includes_original_zero_weight_names_and_does_not_reinvest_cash():
    weights = np.array([[.6, 0., .2]])
    controlled = equal_within_sectors(weights, ["A", "A", "B"])
    np.testing.assert_allclose(controlled, [[.3, .3, .2]])


@pytest.mark.parametrize("weights,sectors", [
    ([[.5, np.nan]], ["A", "B"]),
    ([[.5, -.1]], ["A", "B"]),
    ([[.5, .5]], ["A"]),
    ([[.5, .5]], ["A", None]),
    ([.5, .5], ["A", "B"]),
])
def test_rejects_invalid_or_misaligned_inputs(weights, sectors):
    with pytest.raises(ValueError):
        equal_within_sectors(weights, sectors)
