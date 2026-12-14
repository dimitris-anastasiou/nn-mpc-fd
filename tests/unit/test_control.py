"""Check sequence scoring, first action and invalid rollouts."""

import numpy as np
import pytest

from learned_mpc.adaptive import adaptive_action
from learned_mpc.controller import Controller


pytestmark = pytest.mark.unit


def test_horizon() -> None:
    """
    Compare the selected first input against independently scored two-step sequences.
    """
    # Fix the sample population before scoring the scalar integrator.
    seed = 4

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
    sequences = np.random.default_rng(seed).uniform(-1, 1, (12, 2))
    sequences[0] = 0
    error = np.cumsum(sequences, axis=1) - 1
    costs = error[:, 0]**2 + 5 * error[:, 1]**2 + 0.001 * (sequences**2).sum(axis=1)

    # Require a first action from the winning sequence without mutating the caller.
    controller = Controller(advance, lambda point: (point, np.zeros(2)), 1., horizon=2, candidates=12, seed=seed)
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


def test_adaptive() -> None:
    """
    Check feedback direction, gain and input ownership on a two-step rollout.
    """
    # Use a point moving towards the origin to select the second action.
    initial = np.zeros(2)
    state = np.array([2., 0., 0., 0.])

    # Apply the known one-metre displacement independently of torque.
    result = adaptive_action(
        lambda current, torque, dt: np.subtract(current, [1., 0., 0., 0.]),
        lambda current: (current[:2], current[2:]), state, np.zeros(2), initial, 0.1, horizon=2,
    )
    np.testing.assert_allclose(result, [-0.005 / 1.5, 0])
    np.testing.assert_array_equal(initial, [0., 0.])


def test_adaptive_limits() -> None:
    """
    Reject malformed rollouts and retain the first bounded action on a tie.
    """
    # Keep the state fixed and read position and velocity from its halves.
    initial_state = np.zeros(4)

    def endpoint(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Partition the point state.

        Args:
            state: Position and velocity.

        Returns:
            Two planar vectors.
        """
        # Separate the two Cartesian quantities.
        return state[:2], state[2:]

    # Check the torque bounds before using the result in a controller.
    inputs = (lambda state, torque, dt: state, endpoint, initial_state, np.zeros(2))
    np.testing.assert_allclose(adaptive_action(*inputs, np.array([2., -2.]), 0.1), [1., -1.])

    # Reject invalid budgets, torque dimensions and nonfinite commands.
    for torque, dt in [(np.zeros(2), 0), (np.zeros(1), 1), (np.array([np.nan, 0]), 1)]:
        with pytest.raises(ValueError):
            adaptive_action(*inputs, torque, dt)

    # Stop before a nonfinite prediction can become the selected action.
    with pytest.raises(ValueError):
        adaptive_action(lambda *args: np.full(4, np.nan), *inputs[1:], np.zeros(2), 0.1)
