"""Check absolute state updates and data validation."""


import numpy as np
import pytest
import torch
from planar_dynamics.chain import Chain

from learned_mpc.data import collect
from learned_mpc.model import Dynamics
from learned_mpc.training import fit


pytestmark = pytest.mark.unit


def test_transition() -> None:
    """
    Ensure a zero acceleration advances position once and preserves velocity.
    """
    # Remove all learned acceleration to recover a constant-rate trajectory.
    model = Dynamics(1, 0.1)

    # Zero the learned coefficients for an exact constant-rate test.
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    result = model.step(np.array([1., 2.]), np.zeros(1), 0.1)
    np.testing.assert_allclose(result, [1.2, 2.])
    with pytest.raises(ValueError):
        model.step(np.zeros(2), np.zeros(1), 0.2)


def test_invalid_data() -> None:
    """
    Reject malformed trajectory shapes and nonfinite measurements.
    """
    # Check model and collection parameters before allocating batches.
    with pytest.raises(ValueError):
        Dynamics(1, 0)
    with pytest.raises(ValueError):
        collect(Chain([1], [1]), 0, 1, 0.01, 0)

    # Break one dataset invariant per call.
    states = np.zeros((3, 3, 2))
    actions = np.zeros((3, 2, 1))

    # Verify each malformed trajectory is rejected before training.
    for invalid in (actions[0], actions[:2], actions + np.nan):
        with pytest.raises(ValueError):
            fit(states, invalid, 0.01)
