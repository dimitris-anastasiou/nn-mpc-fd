"""Test absolute state prediction, training passes and checkpoint restoration."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from planar_dynamics.chain import Chain

from learned_mpc.data import collect
from learned_mpc.model import Dynamics, fit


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


def test_epochs(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify that each epoch visits all training batches.

    Args:
        monkeypatch: Counter for actual optimizer updates.
    """
    # Six runs leave four training trajectories of twenty steps each.
    states, actions = collect(Chain([1], [1]), 6, 20, 0.01, 5)
    updates = []
    original = torch.optim.Adam.step

    def record(optimizer: torch.optim.Adam) -> None:
        """
        Count and execute one update.

        Args:
            optimizer: Live Adam optimizer.
        """
        # Preserve the real parameter update.
        updates.append(1)
        original(optimizer)

    # Expect two complete batches and one remainder per epoch.
    monkeypatch.setattr(torch.optim.Adam, 'step', record)
    _, metrics = fit(states, actions, 0.01, epochs=2)
    assert len(updates) == 6
    assert np.isfinite(list(metrics.values())).all()


def test_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Run the complete comparison and restore a three-link model.

    Args:
        tmp_path: Checkpoint directory.
        monkeypatch: Temporary command arguments.
    """
    # Verify the saved link count and uniform prediction interval.
    path = tmp_path / 'model.pt'
    monkeypatch.setattr(sys, 'argv', ['learned_mpc', '--links', '3', '--epochs', '1', '--save', str(path)])
    runpy.run_module('learned_mpc', run_name='__main__')
    model = Dynamics.load(path)
    assert model.size == 3 and model.dt == 0.01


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
