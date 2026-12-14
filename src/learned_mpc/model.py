"""Learn accelerations and integrate them once to obtain absolute next states."""

from pathlib import Path

import numpy as np
import torch
from torch import nn


# ----------------------------------------------------------------------------------------------
# Learned transition
# ----------------------------------------------------------------------------------------------

class Dynamics(nn.Module):
    """Predict planar joint motion for a fixed time interval."""


    def __init__(self, size: int, dt: float) -> None:
        """
        Build a joint-count-dependent acceleration network.

        Args:
            size: Number of links.
            dt: Integration duration in seconds.
        """
        # Match input and output dimensions to the link count.
        super().__init__()
        if size < 1 or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid model size or time step')
        self.size = size
        self.dt = dt
        self.network = nn.Sequential(
            nn.Linear(3 * size, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, size)
        )


    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Advance a batch of states without adding the initial state twice.

        Args:
            states: Joint angles followed by joint rates.
            actions: Applied torque vectors.

        Returns:
            Absolute next states with the same leading dimensions as the input.
        """
        # Integrate predicted acceleration using the same convention as the reference arm.
        angles, rates = states.split(self.size, dim=-1)
        acceleration = self.network(torch.cat((states, actions), dim=-1))
        positions = angles + self.dt * rates + 0.5 * self.dt**2 * acceleration
        return torch.cat((positions, rates + self.dt * acceleration), dim=-1)


    @torch.inference_mode()
    def step(self, state: np.ndarray, torque: np.ndarray, dt: float) -> np.ndarray:
        """
        Adapt a single learned transition to the reference model interface.

        Args:
            state: Joint coordinates and rates.
            torque: One torque per link.
            dt: Requested interval in seconds.

        Returns:
            Absolute next state as a NumPy vector.
        """
        # Prevent mismatched horizons when substituting the learned model.
        if dt != self.dt:
            raise ValueError('Prediction interval differs from training')
        return self(torch.as_tensor(state, dtype=torch.float32), torch.as_tensor(torque, dtype=torch.float32)).numpy()


    def save(self, path: Path) -> None:
        """
        Save model dimensions and parameters together.

        Args:
            path: Destination checkpoint.
        """
        # Store tensors and scalar metadata without pickling the module.
        torch.save({'size': self.size, 'dt': self.dt, 'weights': self.state_dict()}, path)


    @classmethod
    def load(cls, path: Path) -> 'Dynamics':
        """
        Restore an inference model.

        Args:
            path: Trusted local checkpoint.

        Returns:
            CPU model with its training interval restored.
        """
        # Load parameters against the saved model shape.
        data = torch.load(path, map_location='cpu', weights_only=True)
        model = cls(data['size'], data['dt'])
        model.load_state_dict(data['weights'])
        return model.eval()
