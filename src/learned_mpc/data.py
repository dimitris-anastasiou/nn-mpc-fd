"""Collect reference trajectories with known time steps and torque schedules."""

import numpy as np
from planar_dynamics.chain import Chain


# ----------------------------------------------------------------------------------------------
# Reference trajectories
# ----------------------------------------------------------------------------------------------

def collect(arm: Chain, runs: int, steps: int, dt: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample independent initial conditions with three excitation schedules.

    Args:
        arm: Reference chain.
        runs: Number of independent trajectories.
        steps: Intervals per trajectory.
        dt: Interval in seconds.
        seed: Random seed for initial angles and torques.

    Returns:
        State history with one extra initial sample and aligned torques, indexed by run and time.
    """
    # Keep the trajectory dimension intact for leakage-free splitting.
    if runs < 1 or steps < 1:
        raise ValueError('Expected nonempty trajectories')
    random = np.random.default_rng(seed)
    states = np.zeros((runs, steps + 1, 2 * arm.size))
    states[:, 0, :arm.size] = random.uniform(-np.pi, np.pi, (runs, arm.size))
    actions = random.uniform(-1, 1, (runs, steps, arm.size))

    # Alternate independent noise, ramps and piecewise constant inputs.
    for index in range(runs):
        if index % 3 == 1:
            actions[index] = np.linspace(np.zeros(arm.size), actions[index, -1], steps)
        elif index % 3 == 2:
            actions[index] = np.repeat(actions[index, ::5], 5, axis=0)[:steps]

        # Record the absolute next state after every applied torque.
        for step, torque in enumerate(actions[index]):
            states[index, step + 1] = arm.step(states[index, step], torque, dt)
    return states, actions
