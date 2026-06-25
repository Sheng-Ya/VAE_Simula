"""Patch-based decoder for 3D cardiac point clouds with per-substructure output.

Maps a latent vector ``z`` of shape ``(B, latent_dim)`` to:

- Coarse point cloud: ``(B, 4, m, 3)`` — 4 substructures × m patch centres × xyz.
- Dense point cloud:  ``(B, 4, m*16, 3)`` — 4 substructures × m*16 dense points × xyz.

Architecture (FoldingNet / AtlasNet inspired, 4 independent substructure heads):

1. MLP: ``z`` -> coarse patches ``(B, 4, m, 3)`` for all 4 substructures at once.
2. For the dense stage, process all 4 substructures in parallel by folding the
   substructure dimension into the batch dimension: ``(B*4, …)``.
3. Tile ``z``, coarse patches, and a 4×4 2-D grid across all ``m * 16``
   dense points per substructure.
4. ``Conv1d`` based MLP: predict residual xyz offsets.
5. Add offsets to the tiled coarse positions (residual connection).
6. Unfold back to ``(B, 4, m*16, 3)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

#: Number of anatomical substructures (LV=1, RV=2, RVFW=3, EPI=4).
N_SUBSTRUCTURES: int = 4


class PointCloudDecoder(nn.Module):
    """Patch-based decoder mapping a latent vector to per-substructure 3D point clouds.

    Args:
        latent_dim: Dimensionality of the input latent vector. Defaults to
            16.
        m: Number of coarse patch centres per substructure. The dense output
            has ``m * 16`` points per substructure (4 × 4 grid per patch).
            Defaults to 256.
    """

    def __init__(self, latent_dim: int = 16, m: int = 256) -> None:
        super().__init__()
        self._latent_dim = latent_dim
        self._m = m
        self._n_sub = N_SUBSTRUCTURES
        self._grid_size = 4
        self._grid_points = self._grid_size**2  # 16 points per patch

        # MLP: latent_dim -> (4 substructures * m patch centres * 3 coords)
        self.mlp_coarse = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self._n_sub * m * 3),
        )

        # Dense refinement: (latent_dim + 3 + 2) channels -> 3 offsets
        # Shared across all 4 substructures (substructure dim folded into batch).
        self.dense_mlp = nn.Sequential(
            nn.Conv1d(latent_dim + 3 + 2, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                64, 3, kernel_size=1
            ),  # Linear head: No ReLU or BN at the final output!
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_grid(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Build a tiled 4 × 4 2-D grid for all m patches.

        Returns:
            Float tensor of shape ``(B, 2, m * 16)``.
        """
        steps = torch.linspace(-1.0, 1.0, self._grid_size, device=device)
        gx, gy = torch.meshgrid(steps, steps, indexing="ij")
        grid = torch.stack([gx.flatten(), gy.flatten()], dim=0)  # (2, 16)
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1)  # (B, 2, 16)
        grid = grid.repeat(1, 1, self._m)  # (B, 2, m*16)
        return grid

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode a latent vector to per-substructure coarse and dense point clouds.

        Args:
            z: Float tensor of shape ``(B, latent_dim)``.

        Returns:
            Tuple ``(coarse, dense)`` where:
            - ``coarse`` has shape ``(B, 4, m, 3)`` — 4 substructures × m patch
              centres × xyz.
            - ``dense``  has shape ``(B, 4, m * 16, 3)`` — 4 substructures ×
              m * 16 dense points × xyz.
        """
        B = z.size(0)
        device = z.device
        n_dense = self._m * self._grid_points  # m * 16

        # ------------------------------------------------------------------
        # 1. Coarse stage: single MLP producing all 4 substructures at once.
        #    (B, latent_dim) -> (B, 4 * m * 3) -> (B, 4, m, 3)
        # ------------------------------------------------------------------
        coarse = self.mlp_coarse(z).view(B, self._n_sub, self._m, 3)

        # ------------------------------------------------------------------
        # 2. Dense stage: fold the substructure dimension into the batch so
        #    the shared MLP processes all 4 substructures in parallel.
        #    Effective batch size: B_eff = B * n_sub
        # ------------------------------------------------------------------
        B_eff = B * self._n_sub

        # z: (B, D) -> (B, 1, D) -> (B, n_sub, D) -> (B_eff, D)
        z_exp = (
            z.unsqueeze(1).expand(-1, self._n_sub, -1).reshape(B_eff, self._latent_dim)
        )

        # coarse: (B, n_sub, m, 3) -> (B_eff, m, 3) -> (B_eff, 3, m) -> (B_eff, 3, n_dense)
        coarse_flat = coarse.reshape(B_eff, self._m, 3).permute(
            0, 2, 1
        )  # (B_eff, 3, m)
        coarse_tiled = coarse_flat.repeat_interleave(
            self._grid_points, dim=2
        )  # (B_eff, 3, n_dense)

        # z_tiled: (B_eff, D, n_dense)
        z_tiled = z_exp.unsqueeze(-1).expand(-1, -1, n_dense)

        # grid: (B_eff, 2, n_dense)
        grid = self._make_grid(B_eff, device)

        # Concatenate: (B_eff, D + 3 + 2, n_dense)
        concat = torch.cat([z_tiled, coarse_tiled, grid], dim=1)

        # Residual offsets: (B_eff, 3, n_dense)
        offsets = self.dense_mlp(concat)

        # Dense = coarse positions + offsets: (B_eff, 3, n_dense)
        dense_flat = coarse_tiled + offsets

        # ------------------------------------------------------------------
        # 3. Unfold back to (B, n_sub, n_dense, 3)
        # ------------------------------------------------------------------
        # (B_eff, 3, n_dense) -> (B_eff, n_dense, 3) -> (B, n_sub, n_dense, 3)
        dense = dense_flat.permute(0, 2, 1).reshape(B, self._n_sub, n_dense, 3)

        return coarse, dense
