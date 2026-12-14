"""Check action choice, independent rollouts and the receding-horizon contract."""

import numpy as np
import pytest

from learned_mpc.controller import Controller


def test_horizon() -> None:
    """
    Compare the selected first input against independently scored two-step sequences.
    """
    # Use a scalar integrator with zero endpoint velocity for an analytical score.
    def advance(state: np.ndarray, torque: np.ndarray, dt: float) -> np.ndarray:
        """
        Integrate a scalar input in place to expose aliasing.

        Args:
            state: Two-coordinate test state.
            torque: One input.
            dt: Elapsed interval.

        Returns:
            Updated test vector.
        """
        # Deliberately mutate the rollout copy.
        state[0] += dt * torque[0]
        return state

    # Score the exact sampled population independently of the controller.
    sequences = np.random.default_rng(4).uniform(-1, 1, (12, 2))
    sequences[0] = 0
    error = np.cumsum(sequences, axis=1) - 1
    costs = error[:, 0]**2 + 5 * error[:, 1]**2 + 0.001 * (sequences**2).sum(axis=1)

    # Require a first action from the winning sequence without mutating the caller.
    controller = Controller(advance, lambda point: (point, np.zeros(2)), 1., horizon=2, candidates=12, seed=4)
    state = np.zeros(2)
    action = controller.action(state, np.array([1., 0.]))
    np.testing.assert_allclose(action, [sequences[costs.argmin(), 0]])
    np.testing.assert_array_equal(state, np.zeros(2))


def test_invalid_rollout() -> None:
    """
    Reject bad budgets and nonfinite predictions.
    """
    # Make every prediction invalid while keeping the observed state finite.
    with pytest.raises(ValueError):
        Controller(None, None, 0)
    controller = Controller(lambda state, torque, dt: state, lambda point: (np.full(2, np.nan), point), 1.)

    # Check odd dimensions, nonfinite inputs and invalid predictions.
    for state in (np.zeros(3), np.full(2, np.nan), np.zeros(2)):
        with pytest.raises(ValueError):
            controller.action(state, np.ones(2))
