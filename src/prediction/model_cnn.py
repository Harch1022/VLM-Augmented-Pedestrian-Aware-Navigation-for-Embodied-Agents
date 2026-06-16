"""Lightweight CNN/TCN-style trajectory predictor.

The model consumes observed BEV trajectories with shape `[batch, obs_len, 2]`
and predicts future coordinates with shape `[batch, pred_len, 2]`.
"""

from __future__ import annotations

import torch
from torch import nn


class CNNPredictor(nn.Module):
    """Small 1D convolutional trajectory predictor for Mac-friendly training."""

    def __init__(
        self,
        obs_len: int = 8,
        pred_len: int = 12,
        hidden_dim: int = 64,
        num_layers: int = 3,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if obs_len < 2:
            raise ValueError("obs_len must be at least 2.")
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        self.obs_len = obs_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.kernel_size = kernel_size

        layers: list[nn.Module] = []
        in_channels = 2
        padding = kernel_size // 2
        for _ in range(num_layers):
            layers.extend(
                [
                    nn.Conv1d(in_channels, hidden_dim, kernel_size=kernel_size, padding=padding),
                    nn.ReLU(),
                    nn.LayerNorm([hidden_dim, obs_len]),
                ]
            )
            in_channels = hidden_dim

        self.encoder = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim * obs_len, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, pred_len * 2),
        )

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        """Predict future coordinates from observed coordinates."""
        if observed.ndim != 3 or observed.shape[-1] != 2:
            raise ValueError("observed must have shape [batch, obs_len, 2].")

        features = observed.transpose(1, 2)
        encoded = self.encoder(features)
        output = self.head(encoded)
        return output.reshape(observed.shape[0], self.pred_len, 2)
