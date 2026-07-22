"""Patch-based decoder for 3D cardiac point clouds with per-substructure output.

Maps a latent vector ``z`` of shape ``(B, latent_dim)`` to per-substructure
coarse and dense point clouds.

``m`` may be given as:

- a single ``int`` — uniform patch count for all 4 substructures. Outputs are
  stacked **tensors** ``(B, 4, m, 3)`` / ``(B, 4, m*16, 3)`` (backward compatible).
- a length-``S`` sequence (one budget per substructure; ``S=4`` for the
  ``(m_LV, m_RV, m_RVFW, m_EPI)`` atlas scheme, ``S=3`` for the RVFW-merged scheme
  matching the MVD cohort) — a per-substructure point budget so sparse/thin
  structures (e.g. RVFW) are not over-generated. Outputs are **lists** of ``S``
  tensors ``(B, m_i, 3)`` / ``(B, m_i*16, 3)``. This is the
  "per-substructure point budgets" crispness lever (memory
  ``reconstruction-diagnosis`` #2): the old uniform ``m*16`` emitted ~2048 points
  for the 78-point RVFW (26× over), so surplus points sprayed off the thin sheet
  and dominated the precision error.

Architecture (FoldingNet / AtlasNet inspired):

1. MLP: ``z`` -> per-substructure coarse patches, one chunk of size ``m_i`` each.
2. For each substructure, tile ``z``, its coarse patches, and a 4×4 2-D grid over
   its ``m_i * 16`` dense points; concatenate all substructures along the point
   axis and run a single shared ``Conv1d`` MLP (one call for all substructures).
3. Add the predicted residual offsets to the tiled coarse positions.
4. Split back into per-substructure outputs.

The uniform-``int`` path is numerically identical to processing each
substructure separately: the dense MLP is a 1×1 Conv1d (pointwise) and its
BatchNorm pools per channel over the same set of points either way.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

#: Number of anatomical substructures (LV=1, RV=2, RVFW=3, EPI=4).
N_SUBSTRUCTURES: int = 4


class PointCloudDecoder(nn.Module):
    """Patch-based decoder mapping a latent vector to per-substructure 3D point clouds.

    Args:
        latent_dim: Dimensionality of the input latent vector. Defaults to 16.
        m: Number of coarse patch centres. Either a single ``int`` (uniform
            across the 4 substructures — outputs stacked tensors) or a length-4
            sequence of per-substructure budgets (outputs lists). The dense
            output has ``m_i * 16`` points per substructure (4×4 grid per patch).
            Defaults to 256.
    """

    def __init__(self, latent_dim: int = 16, m: int | Sequence[int] = 256) -> None:
        super().__init__()
        self._latent_dim = latent_dim
        self._grid_size = 4
        self._grid_points = self._grid_size**2  # 16 points per patch

        if isinstance(m, int):
            # Uniform int -> the default 4-substructure scheme (backward compatible).
            self._uniform = True
            self._n_sub = N_SUBSTRUCTURES
            self._m_list = [m] * self._n_sub
        else:
            # Per-substructure budget: the number of substructures is the sequence
            # length (4 for the LV/RV/RVFW/EPI atlas scheme, 3 for the RVFW-merged
            # scheme that matches the MVD cohort — see memory mvd-data-ingestion).
            m_list = list(m)
            if len(m_list) < 1:
                raise ValueError(f"m must be an int or a non-empty sequence, got {m}")
            self._uniform = False
            self._n_sub = len(m_list)
            self._m_list = m_list
        #: Uniform patch count (only meaningful when ``m`` was an int).
        self._m = self._m_list[0] if self._uniform else None
        total_coarse = sum(self._m_list)

        # MLP: latent_dim -> (sum_i m_i) patch centres * 3 coords.
        # For a uniform int m this is 4 * m * 3 (unchanged from before).
        self.mlp_coarse = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, total_coarse * 3),
        )

        # Dense refinement: (latent_dim + 3 + 2) channels -> 3 offsets.
        # Shared across all substructures (concatenated along the point axis).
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

    def _make_grid(
        self, batch_size: int, m_patches: int, device: torch.device
    ) -> torch.Tensor:
        """Build a tiled 4 × 4 2-D grid for ``m_patches`` patches.

        Returns:
            Float tensor of shape ``(B, 2, m_patches * 16)``.
        """
        steps = torch.linspace(-1.0, 1.0, self._grid_size, device=device)
        gx, gy = torch.meshgrid(steps, steps, indexing="ij")
        grid = torch.stack([gx.flatten(), gy.flatten()], dim=0)  # (2, 16)
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1)  # (B, 2, 16)
        grid = grid.repeat(1, 1, m_patches)  # (B, 2, m_patches*16)
        return grid

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, z: torch.Tensor):
        """Decode a latent vector to per-substructure coarse and dense point clouds.

        Args:
            z: Float tensor of shape ``(B, latent_dim)``.

        Returns:
            Tuple ``(coarse, dense)``. For uniform ``int`` ``m`` these are
            tensors ``(B, 4, m, 3)`` / ``(B, 4, m*16, 3)``; for a per-substructure
            budget they are lists of 4 tensors ``(B, m_i, 3)`` / ``(B, m_i*16, 3)``.
        """
        B = z.size(0)
        device = z.device

        # ------------------------------------------------------------------
        # 1. Coarse stage: single MLP, then split into per-substructure chunks.
        # ------------------------------------------------------------------
        coarse_all = self.mlp_coarse(z)  # (B, sum_m * 3)
        coarse_list = []
        off = 0
        for m_i in self._m_list:
            chunk = coarse_all[:, off * 3 : (off + m_i) * 3].reshape(B, m_i, 3)
            coarse_list.append(chunk)
            off += m_i

        # ------------------------------------------------------------------
        # 2. Dense stage: build the tiled (z, coarse, grid) features for each
        #    substructure, concatenate along the point axis, and run the shared
        #    1×1-conv MLP once for all substructures.
        # ------------------------------------------------------------------
        feats = []
        coarse_tiled_list = []
        for i, m_i in enumerate(self._m_list):
            n_dense_i = m_i * self._grid_points
            coarse_flat = coarse_list[i].permute(0, 2, 1)  # (B, 3, m_i)
            coarse_tiled = coarse_flat.repeat_interleave(
                self._grid_points, dim=2
            )  # (B, 3, n_dense_i)
            z_tiled = z.unsqueeze(-1).expand(-1, -1, n_dense_i)  # (B, D, n_dense_i)
            grid = self._make_grid(B, m_i, device)  # (B, 2, n_dense_i)
            feats.append(torch.cat([z_tiled, coarse_tiled, grid], dim=1))
            coarse_tiled_list.append(coarse_tiled)

        concat = torch.cat(feats, dim=2)  # (B, D+3+2, N_total)
        offsets = self.dense_mlp(concat)  # (B, 3, N_total)
        dense_flat_all = torch.cat(coarse_tiled_list, dim=2) + offsets  # (B, 3, N_total)

        # ------------------------------------------------------------------
        # 3. Split back into per-substructure dense clouds.
        # ------------------------------------------------------------------
        dense_list = []
        off = 0
        for m_i in self._m_list:
            n_dense_i = m_i * self._grid_points
            d = dense_flat_all[:, :, off : off + n_dense_i].permute(0, 2, 1)
            dense_list.append(d)  # (B, n_dense_i, 3)
            off += n_dense_i

        if self._uniform:
            return torch.stack(coarse_list, dim=1), torch.stack(dense_list, dim=1)
        return coarse_list, dense_list
