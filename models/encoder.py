"""PointNet-style encoder for labelled cardiac point clouds.

Maps a ``(B, 4, N)`` input tensor (channels: x, y, z, region label) to a
pair of latent Gaussian parameters ``(mu, logvar)`` each of shape
``(B, latent_dim)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.blocks import ConvBlock


class PointCloudEncoder(nn.Module):
    """PointNet-style encoder with a learnable residual connection.

    Architecture:
    1. ``conv1``: ``(B, 4, N)`` -> ``(B, 256, N)``
    2. Residual add: ``conv1(x) + residual_proj(x)`` where
       ``residual_proj`` is a learnable 1×1 Conv1d projecting the 4-channel
       input to 256 channels, matching the ``conv1`` output dimension.
    3. ``conv2``: ``(B, 256, N)`` -> ``(B, 1024, N)``
    4. Global max-pool: ``(B, 1024)``
    5. Two linear heads: ``mu`` and ``logvar`` each ``(B, latent_dim)``

    Args:
        n_points: Number of structural points in the input point cloud.
            Defaults to 5660 (LV + RV + RVFW + EPI).
        latent_dim: Dimensionality of the latent space. Defaults to 16.
    """

    def __init__(
        self,
        n_points: int = 5660,
        latent_dim: int = 16,
    ) -> None:
        super().__init__()
        self._n = n_points
        self._latent_dim = latent_dim

        # Initial per-point feature extraction: 4 channels -> 256
        self.conv1 = ConvBlock(4, 256)

        # Learnable 1×1 Conv1d residual projection: 4 channels -> 256
        # Maps the block-1 input to the same dimension as the block-1 output
        # so the two tensors can be added element-wise.
        self.residual_proj = nn.Conv1d(4, 256, kernel_size=1)

        # Second convolution: 256 (residual-added) -> 1024
        self.conv2 = ConvBlock(256, 1024)

        # Global descriptor: (B, 1024, N) -> (B, 1024)
        self.global_pool = nn.AdaptiveMaxPool1d(1)

        # Latent heads
        self.mlp_mu = nn.Linear(1024, latent_dim)
        self.mlp_logvar = nn.Linear(1024, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of point clouds to latent Gaussian parameters.

        Args:
            x: Float tensor of shape ``(B, 4, N)`` where the four channels
               are x, y, z coordinates and a scalar region label.

        Returns:
            Tuple ``(mu, logvar)`` of float tensors each shaped
            ``(B, latent_dim)``.
        """
        # (B, 4, N) -> (B, 256, N)
        features = self.conv1(x)

        # Residual: project input to 256 channels and add element-wise
        residual = self.residual_proj(x)  # (B, 256, N)
        features = features + residual     # (B, 256, N)

        # (B, 256, N) -> (B, 1024, N)
        features2 = self.conv2(features)

        # Global max-pool -> (B, 1024)
        global_feat = self.global_pool(features2).squeeze(-1)

        mu = self.mlp_mu(global_feat)      # (B, latent_dim)
        logvar = self.mlp_logvar(global_feat)  # (B, latent_dim)

        return mu, logvar
