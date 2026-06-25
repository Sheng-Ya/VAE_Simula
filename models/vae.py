"""Full PointVAE model combining encoder, reparameterization, and decoder.

Forward pass:
    x (B, 4, N) -> encoder -> (mu, logvar) -> reparameterize -> z
    z (B, D)    -> decoder -> (coarse (B, 4, m, 3), dense (B, 4, m*16, 3))

Returns (coarse, dense, mu, logvar) for use with ``vae_loss``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.decoder import PointCloudDecoder
from models.encoder import PointCloudEncoder


class PointVAE(nn.Module):
    """Variational Autoencoder for cardiac point clouds.

    Args:
        n_points: Number of structural input points. Defaults to 5660.
        latent_dim: Latent space dimensionality. Defaults to 16.
        m: Number of coarse decoder patches. Defaults to 256.
    """

    def __init__(
        self,
        n_points: int = 5660,
        latent_dim: int = 16,
        m: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = PointCloudEncoder(n_points=n_points, latent_dim=latent_dim)
        self.decoder = PointCloudDecoder(latent_dim=latent_dim, m=m)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + eps * std.

        Args:
            mu: Mean tensor of shape ``(B, D)``.
            logvar: Log-variance tensor of shape ``(B, D)``.

        Returns:
            Sampled latent vector of shape ``(B, D)``.
        """
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, reparameterize, and decode a batch of point clouds.

        Args:
            x: Input tensor of shape ``(B, 4, N)`` — channels x, y, z,
               region label.

        Returns:
            Tuple ``(coarse, dense, mu, logvar)`` where:
            - ``coarse`` shape ``(B, 4, m, 3)``       — coarse patch centres.
            - ``dense``  shape ``(B, 4, m * 16, 3)``  — dense reconstruction.
            - ``mu``     shape ``(B, latent_dim)`` — posterior mean.
            - ``logvar`` shape ``(B, latent_dim)`` — posterior log-variance.
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        coarse, dense = self.decoder(z)
        return coarse, dense, mu, logvar
