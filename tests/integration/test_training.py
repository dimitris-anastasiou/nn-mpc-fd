"""Check minibatches, checkpoint reload and CLI execution."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from planar_dynamics.chain import Chain

from learned_mpc.data import collect
from learned_mpc.model import Dynamics
from learned_mpc.training import fit


pytestmark = pytest.mark.integration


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
