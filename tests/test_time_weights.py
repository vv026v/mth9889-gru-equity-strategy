import numpy as np
import pytest
import torch
from equity.models import time_decay_weights, _batch_loss


def test_half_life_elapsed_time_and_equal_date_rows():
    groups = np.array([0, 0, 13, 26, 26])
    weights = time_decay_weights(groups, 13)
    np.testing.assert_allclose(weights / weights[-1], [.25, .25, .5, 1, 1])
    assert weights.mean() == pytest.approx(1)
    np.testing.assert_allclose(time_decay_weights(groups + 500, 13), weights)
    np.testing.assert_array_equal(time_decay_weights(groups, None), np.ones(5))


@pytest.mark.parametrize("half_life", [0, -1, np.inf, np.nan])
def test_invalid_half_life(half_life):
    with pytest.raises(ValueError):
        time_decay_weights([0, 1], half_life)


def test_weighted_ic_loss_retains_global_weights_in_single_date_batches():
    # Older date ranks perfectly backwards; newer date perfectly forwards.
    prediction = torch.tensor([1., 2., 3., 1., 2., 3.], requires_grad=True)
    target = torch.tensor([3., 2., 1., 1., 2., 3.])
    weights = time_decay_weights([0, 13], 13)
    loss = _batch_loss(prediction, target, [3, 3], "ic", weights)
    assert loss.item() == pytest.approx(-1 / 3, abs=1e-6)
    separate = sum(_batch_loss(prediction[i:i+3], target[i:i+3], [3], "ic", weights[j:j+1])
                   for j, i in enumerate([0, 3])) / 2
    assert separate.item() == pytest.approx(loss.item())
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert _batch_loss(prediction, target, [3, 3], "ic").item() == pytest.approx(0, abs=1e-6)


def test_weighted_mse_does_not_drop_date_weights():
    prediction = torch.zeros(4)
    target = torch.tensor([1., 1., 2., 2.])
    loss = _batch_loss(prediction, target, [2, 2], "mse", np.array([.5, 1.5]))
    assert loss.item() == pytest.approx(3.25)
