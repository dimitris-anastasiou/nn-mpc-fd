"""Fit acceleration networks using disjoint training, validation and test trajectories."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .model import Dynamics


# ----------------------------------------------------------------------------------------------
# Training and evaluation
# ----------------------------------------------------------------------------------------------

def fit(
    states: np.ndarray, actions: np.ndarray, dt: float, epochs: int = 20, seed: int = 42
) -> tuple[Dynamics, dict[str, float]]:
    """
    Train, select and evaluate using disjoint trajectories.

    Args:
        states: Absolute states shaped (runs, steps + 1, 2 * links).
        actions: Torques shaped (runs, steps, links).
        dt: Uniform interval in seconds.
        epochs: Complete training passes.
        seed: Trajectory split and training seed.

    Returns:
        Best validation model and one-step and open-loop test errors.
    """
    # Require complete finite trajectories for training, validation and testing.
    if actions.ndim != 3 or epochs < 1:
        raise ValueError('Expected a torque history and positive epoch count')
    runs, steps, size = actions.shape
    if runs < 3 or not steps or states.shape != (runs, steps + 1, 2 * size):
        raise ValueError('Expected at least three aligned trajectories')
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError('Nonfinite trajectory')

    # Split runs before flattening the independent training transitions.
    order = np.random.default_rng(seed).permutation(runs)
    count = max(1, runs // 5)
    test, validation, train = np.split(order, [count, 2 * count])
    history = torch.tensor(states, dtype=torch.float32)
    torque = torch.tensor(actions, dtype=torch.float32)
    dataset = TensorDataset(
        history[train, :-1].flatten(0, 1), torque[train].flatten(0, 1), history[train, 1:].flatten(0, 1)
    )
    batches = DataLoader(dataset, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))

    # Initialize without altering the caller's random stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Dynamics(size, dt)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    best_loss = np.inf
    best_weights = None

    # Complete every batch before comparing validation error.
    for _ in range(epochs):
        # Backpropagate through one absolute-state prediction per example.
        for inputs, controls, labels in batches:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(inputs, controls), labels)
            loss.backward()
            optimizer.step()

        # Select weights using validation runs only.
        with torch.no_grad():
            prediction = model(history[validation, :-1], torque[validation])
            error = nn.functional.mse_loss(prediction, history[validation, 1:]).item()
            if error < best_loss:
                best_loss = error
                best_weights = deepcopy(model.state_dict())

    # Evaluate the selected checkpoint once on held-out trajectories.
    if best_weights is None:
        raise ValueError('Training produced no finite validation loss')
    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        one_step = model(history[test, :-1], torque[test])
        current = history[test, 0]
        rollout = []

        # Reuse predicted states without injecting ground truth.
        for control in torque[test].unbind(dim=1):
            current = model(current, control)
            rollout.append(current)

        # Compare both prediction modes against the same target history.
        errors = {'step': one_step - history[test, 1:], 'rollout': torch.stack(rollout, dim=1) - history[test, 1:]}

    # Keep position and velocity errors in their own units.
    metrics = {}

    # Compute each RMSE over trajectories, intervals and joints.
    for mode, residual in errors.items():
        metrics[mode + '_angle_rmse'] = residual[..., :size].square().mean().sqrt().item()
        metrics[mode + '_rate_rmse'] = residual[..., size:].square().mean().sqrt().item()
    return model, metrics
