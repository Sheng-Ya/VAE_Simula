"""Full PointVAE model combining encoder, reparameterization, and decoder.

Forward pass:
    x (B, 4, N) -> encoder -> (mu, logvar) -> reparameterize -> z
    z (B, D)    -> decoder -> (coarse, dense)

Returns (coarse, dense, mu, logvar) for use with ``vae_loss``.

Optional per-sample coordinate normalization (``normalize=True``): the input xyz
is centred and scaled to unit RMS radius before the encoder, the decoder output
is rescaled back to mm before being returned, so the encoder/decoder operate in
well-conditioned unit space while the loss stays in mm (β/α schedules unchanged).
This is crispness lever #3 in memory ``reconstruction-diagnosis`` — FoldingNet's
grid folds far better into a unit box than into a ±100 mm heart.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from models.decoder import PointCloudDecoder
from models.encoder import PointCloudEncoder


class PointVAE(nn.Module):
    """Variational Autoencoder for cardiac point clouds.

    Args:
        n_points: Number of structural input points. Defaults to 5660.
        latent_dim: Latent space dimensionality. Defaults to 16.
        m: Coarse decoder patch count — an ``int`` (uniform) or a length-4
            sequence of per-substructure budgets. Defaults to 256.
        normalize: If True, per-sample centre + unit-RMS-radius normalization of
            the input xyz before encoding, with the decoder output rescaled back
            to mm. Defaults to False.

    Note:
        The normalization lives in ``forward``, not in the encoder. To obtain
        latents from a ``normalize=True`` model, call ``model(x)`` — calling
        ``model.encoder(x)`` feeds raw mm coordinates to weights fitted on
        unit-scale inputs and silently returns wrong latents.
    """

    def __init__(
        self,
        n_points: int = 5660,
        latent_dim: int = 16,
        m: int | Sequence[int] = 256,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = PointCloudEncoder(n_points=n_points, latent_dim=latent_dim)
        self.decoder = PointCloudDecoder(latent_dim=latent_dim, m=m)
        self._normalize = normalize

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

    @staticmethod
    def _rescale(out, centre: torch.Tensor, scale: torch.Tensor):
        """Map unit-space decoder output back to mm: ``out * scale + centre``.

        Handles both a stacked tensor ``(B, 4, P, 3)`` and a list of per-
        substructure tensors ``(B, P_i, 3)``.
        """
        c = centre.squeeze(-1)  # (B, 3)
        if isinstance(out, (list, tuple)):
            s = scale.view(-1, 1, 1)
            cc = c.view(-1, 1, 3)
            return [o * s + cc for o in out]
        s = scale.view(-1, 1, 1, 1)
        cc = c.view(-1, 1, 1, 3)
        return out * s + cc

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode, reparameterize, and decode a batch of point clouds.

        Args:
            x: Input tensor of shape ``(B, 4, N)`` — channels x, y, z,
               region label.

        Returns:
            Tuple ``(coarse, dense, mu, logvar)``. ``coarse``/``dense`` are
            tensors ``(B, 4, m, 3)`` / ``(B, 4, m*16, 3)`` for a uniform ``m``,
            or lists of 4 per-substructure tensors for a per-substructure budget.
            Coordinates are in mm (rescaled if ``normalize=True``).
        """
        if self._normalize:
            xyz = x[:, :3, :]  # (B, 3, N)
            label = x[:, 3:4, :]  # (B, 1, N)
            centre = xyz.mean(dim=2, keepdim=True)  # (B, 3, 1)
            centred = xyz - centre
            # RMS radius, not the farthest point: one outlying node can't set the
            # scale (decision D3, docs/PLAN.md).
            scale = centred.pow(2).sum(dim=1).mean(dim=1).sqrt().clamp_min(1e-6)  # (B,)
            xyz_n = centred / scale.view(-1, 1, 1)
            x_in = torch.cat([xyz_n, label], dim=1)
        else:
            x_in = x
            centre = scale = None

        mu, logvar = self.encoder(x_in)
        z = self.reparameterize(mu, logvar)
        coarse, dense = self.decoder(z)

        if self._normalize:
            coarse = self._rescale(coarse, centre, scale)
            dense = self._rescale(dense, centre, scale)

        return coarse, dense, mu, logvar
