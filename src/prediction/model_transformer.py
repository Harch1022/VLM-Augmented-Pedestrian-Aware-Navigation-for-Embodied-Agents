"""Lightweight Transformer Encoder trajectory predictor."""

from __future__ import annotations

import torch
from torch import nn


class TransformerPredictor(nn.Module):
    """Small Transformer encoder for BEV trajectory prediction."""

    def __init__(
        self,
        obs_len: int = 8,
        pred_len: int = 12,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if obs_len < 2:
            raise ValueError("obs_len must be at least 2.")
        if pred_len < 1:
            raise ValueError("pred_len must be at least 1.")

        self.obs_len = obs_len
        self.pred_len = pred_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout

        self.input_projection = nn.Linear(2, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, obs_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, pred_len * 2),
        )

    def forward(self, observed: torch.Tensor) -> torch.Tensor:
        """Predict future coordinates from observed coordinates."""
        if observed.ndim != 3 or observed.shape[-1] != 2:
            raise ValueError("observed must have shape [batch, obs_len, 2].")

        encoded_input = self.input_projection(observed) + self.position_embedding
        encoded = self.encoder(encoded_input)
        last_token = encoded[:, -1, :]
        output = self.head(last_token)
        return output.reshape(observed.shape[0], self.pred_len, 2)
