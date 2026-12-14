"""Original adaptive endpoint feedback heuristic for comparison with random shooting."""

import numpy as np

from .controller import Endpoint, Transition


def adaptive_action(
    step: Transition, tip: Endpoint, state: np.ndarray, goal: np.ndarray,
    initial: np.ndarray, dt: float, horizon: int = 10,
) -> np.ndarray:
    """
    Return the lowest instantaneous cost action along one adaptive rollout.

    Args:
        step: Absolute state transition for a torque and duration.
        tip: Endpoint position and velocity from a state.
        state: Relative angles then rates.
        goal: Desired planar position in metres.
        initial: Initial joint torques in N m.
        dt: Positive interval in seconds.
        horizon: Number of feedback adjustments.

    Returns:
        Independent torque vector bounded to one N m per joint.
    """
    # Check dimensions and copy caller data before rolling the model forward.
    if not np.isfinite(dt) or dt <= 0 or horizon < 1:
        raise ValueError('Invalid rollout budget')
    if initial.ndim != 1 or not initial.size or state.shape != (2 * initial.size,) or goal.shape != (2,):
        raise ValueError('Incompatible state, goal or torque')
    if not all(np.isfinite(values).all() for values in (initial, state, goal)):
        raise ValueError('Expected finite inputs')
    predicted = state.copy()
    torque = np.clip(initial, -1.0, 1.0)
    best_cost = np.inf

    # Compare instantaneous endpoint costs along a single evolving trajectory.
    for _ in range(horizon):
        predicted = step(predicted, torque, dt)
        position, velocity = tip(predicted)
        error = position - goal
        distance = np.linalg.norm(error)
        speed = np.linalg.norm(velocity)

        # Express the original logistic position gain as a hyperbolic tangent.
        cost = 2.07 * np.tanh(distance / 2) * distance**2 + 0.8 * (1 + min(speed, 1)) * speed**2
        if not np.isfinite(cost):
            raise ValueError('Nonfinite predicted cost')
        if cost < best_cost:
            best_cost = cost
            best = torque.copy()

        # Alternate horizontal and vertical error components across joints.
        gain = max(0.005 / (1 + 0.5 * distance + 0.5 * speed), 0.001)
        torque = np.clip(torque - gain * np.resize(error, torque.shape), -1.0, 1.0)
    return best
