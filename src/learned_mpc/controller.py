"""Finite-horizon random shooting using interchangeable reference and learned models."""

from collections.abc import Callable

import numpy as np


Transition = Callable[[np.ndarray, np.ndarray, float], np.ndarray]
Endpoint = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# ----------------------------------------------------------------------------------------------
# Receding horizon control
# ----------------------------------------------------------------------------------------------

class Controller:
    """Compare bounded action sequences from a common initial state."""


    def __init__(
        self, step: Transition, tip: Endpoint, dt: float, horizon: int = 10, candidates: int = 64, seed: int = 42
    ) -> None:
        """
        Configure the rollout budget.

        Args:
            step: Absolute next-state function of state, torque and interval.
            tip: Base-frame position and velocity function.
            dt: Prediction interval in seconds.
            horizon: Number of intervals per candidate.
            candidates: Total sequences including the zero baseline.
            seed: Local sampling seed.
        """
        # Allocate a private stream so each call samples a fresh candidate population.
        if not np.isfinite(dt) or dt <= 0 or horizon < 1 or candidates < 2:
            raise ValueError('Expected positive dt, horizon and at least two candidates')
        self.step = step
        self.tip = tip
        self.dt = dt
        self.horizon = horizon
        self.candidates = candidates
        self.random = np.random.default_rng(seed)


    def action(self, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """
        Select the first torque of the lowest-cost predicted sequence.

        Args:
            state: Joint angles followed by rates.
            goal: Desired planar endpoint in metres.

        Returns:
            One bounded torque per joint in N m.
        """
        # Reject malformed observations before allocating rollouts.
        if state.ndim != 1 or not state.size or state.size % 2 or goal.shape != (2,):
            raise ValueError('Invalid state or goal dimensions')
        if not np.isfinite(state).all() or not np.isfinite(goal).all():
            raise ValueError('Expected finite state and goal')

        # Include a zero-torque baseline and samples bounded by one N m.
        shape = (self.candidates, self.horizon, state.size // 2)
        sequences = self.random.uniform(-1, 1, shape)
        sequences[0] = 0
        scores = np.zeros(self.candidates)

        # Restart each candidate from the same observed state.
        for index, sequence in enumerate(sequences):
            predicted = state.copy()

            # Accumulate the full stage cost before applying the terminal penalty.
            for torque in sequence:
                predicted = self.step(predicted, torque, self.dt)
                position, velocity = self.tip(predicted)
                error = position - goal
                scores[index] += error @ error + 0.05 * (velocity @ velocity) + 0.001 * (torque @ torque)

            # Penalize both final distance and failure to come to rest.
            scores[index] += 4 * (error @ error) + velocity @ velocity

        # Replan from the next observation rather than applying the entire sequence.
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite rollout cost')
        return sequences[scores.argmin(), 0].copy()
