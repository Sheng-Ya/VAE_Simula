"""Tests for PointCloudDecoder.

Covers output shapes, dtypes, and sanity checks for the per-substructure
patch-based decoder that maps a latent vector to coarse and dense 3D point
clouds, one set of outputs per anatomical substructure (LV, RV, RVFW, EPI).
"""

from __future__ import annotations

import pytest
import torch

from models.decoder import PointCloudDecoder

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LATENT_DIM: int = 16
M: int = 64  # number of coarse patches (small for fast tests)
BATCH: int = 4
GRID_POINTS: int = 16  # 4x4 grid per patch
N_SUB: int = 4  # number of anatomical substructures


# ---------------------------------------------------------------------------
# Output shape tests
# ---------------------------------------------------------------------------


class TestDecoderOutputShape:
    """Decoder must produce per-substructure coarse and dense output shapes."""

    @pytest.fixture(scope="class")
    def decoder(self) -> PointCloudDecoder:
        return PointCloudDecoder(latent_dim=LATENT_DIM, m=M)

    @pytest.fixture(scope="class")
    def outputs(self, decoder: PointCloudDecoder):
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            return decoder(z)

    def test_returns_two_tensors(self, outputs) -> None:
        assert len(outputs) == 2

    def test_coarse_shape(self, outputs) -> None:
        """Coarse output: (B, 4, m, 3) — 4 substructures, m patches, xyz."""
        coarse, _ = outputs
        assert coarse.shape == (BATCH, N_SUB, M, 3)

    def test_dense_shape(self, outputs) -> None:
        """Dense output: (B, 4, m*16, 3) — 4 substructures, m*16 dense points, xyz."""
        _, dense = outputs
        assert dense.shape == (BATCH, N_SUB, M * GRID_POINTS, 3)

    def test_coarse_dtype(self, outputs) -> None:
        coarse, _ = outputs
        assert coarse.dtype == torch.float32

    def test_dense_dtype(self, outputs) -> None:
        _, dense = outputs
        assert dense.dtype == torch.float32

    def test_no_nan_coarse(self, outputs) -> None:
        coarse, _ = outputs
        assert not torch.isnan(coarse).any()

    def test_no_nan_dense(self, outputs) -> None:
        _, dense = outputs
        assert not torch.isnan(dense).any()


# ---------------------------------------------------------------------------
# Per-substructure tests
# ---------------------------------------------------------------------------


class TestDecoderSubstructure:
    """Each substructure slice must have correct shape and independent tiling."""

    @pytest.fixture(scope="class")
    def decoder(self) -> PointCloudDecoder:
        return PointCloudDecoder(latent_dim=LATENT_DIM, m=M)

    @pytest.mark.parametrize("sub_idx", [0, 1, 2, 3])
    def test_coarse_substructure_shape(self, decoder, sub_idx: int) -> None:
        """Coarse slice for each substructure must be (B, m, 3)."""
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            coarse, _ = decoder(z)
        assert coarse[:, sub_idx, :, :].shape == (BATCH, M, 3)

    @pytest.mark.parametrize("sub_idx", [0, 1, 2, 3])
    def test_dense_substructure_shape(self, decoder, sub_idx: int) -> None:
        """Dense slice for each substructure must be (B, m*16, 3)."""
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            _, dense = decoder(z)
        assert dense[:, sub_idx, :, :].shape == (BATCH, M * GRID_POINTS, 3)

    def test_substructures_differ(self) -> None:
        """Different substructure slices must produce different outputs."""
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=M)
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            coarse, _ = dec(z)
        # Substructure 0 and substructure 1 must not be identical
        assert not torch.allclose(coarse[:, 0], coarse[:, 1])


# ---------------------------------------------------------------------------
# Parameterisation tests
# ---------------------------------------------------------------------------


class TestDecoderParameters:
    """m and latent_dim constructor args must control output sizes."""

    @pytest.mark.parametrize("m", [32, 64, 128])
    def test_m_controls_output_size(self, m: int) -> None:
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=m)
        z = torch.randn(2, LATENT_DIM)
        with torch.no_grad():
            coarse, dense = dec(z)
        assert coarse.shape == (2, N_SUB, m, 3)
        assert dense.shape == (2, N_SUB, m * GRID_POINTS, 3)

    @pytest.mark.parametrize("latent_dim", [8, 16, 32])
    def test_latent_dim_parameter(self, latent_dim: int) -> None:
        dec = PointCloudDecoder(latent_dim=latent_dim, m=M)
        z = torch.randn(2, latent_dim)
        with torch.no_grad():
            coarse, dense = dec(z)
        assert coarse.shape == (2, N_SUB, M, 3)
        assert dense.shape == (2, N_SUB, M * GRID_POINTS, 3)


# ---------------------------------------------------------------------------
# Per-substructure point budgets (m as a length-4 sequence -> list outputs)
# ---------------------------------------------------------------------------


class TestDecoderPerSubstructureBudgets:
    """m=(m0,m1,m2,m3) yields per-substructure lists with matching sizes."""

    M_LIST = (8, 10, 4, 12)

    def test_returns_lists(self) -> None:
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=self.M_LIST)
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            coarse, dense = dec(z)
        assert isinstance(coarse, list) and isinstance(dense, list)
        assert len(coarse) == N_SUB and len(dense) == N_SUB

    def test_per_substructure_sizes(self) -> None:
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=self.M_LIST)
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            coarse, dense = dec(z)
        for i, m_i in enumerate(self.M_LIST):
            assert coarse[i].shape == (BATCH, m_i, 3)
            assert dense[i].shape == (BATCH, m_i * GRID_POINTS, 3)

    def test_rvfw_has_far_fewer_points_than_epi(self) -> None:
        # The whole point: sparse RVFW (idx 2) gets a smaller budget than EPI (3).
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=(94, 108, 8, 147))
        z = torch.randn(2, LATENT_DIM)
        with torch.no_grad():
            _, dense = dec(z)
        assert dense[2].shape[1] < dense[3].shape[1]

    def test_gradients_flow(self) -> None:
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=self.M_LIST)
        z = torch.randn(2, LATENT_DIM)
        coarse, dense = dec(z)
        (sum(c.sum() for c in coarse) + sum(d.sum() for d in dense)).backward()
        for name, param in dec.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"

    def test_uniform_int_still_returns_tensors(self) -> None:
        # Backward compatibility: an int m must still stack into tensors.
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=M)
        z = torch.randn(BATCH, LATENT_DIM)
        with torch.no_grad():
            coarse, dense = dec(z)
        assert torch.is_tensor(coarse) and coarse.shape == (BATCH, N_SUB, M, 3)


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


class TestDecoderBatchInvariance:
    @pytest.mark.parametrize("batch_size", [1, 2, 8])
    def test_variable_batch_size(self, batch_size: int) -> None:
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=M)
        z = torch.randn(batch_size, LATENT_DIM)
        with torch.no_grad():
            coarse, dense = dec(z)
        assert coarse.shape == (batch_size, N_SUB, M, 3)
        assert dense.shape == (batch_size, N_SUB, M * GRID_POINTS, 3)


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------


class TestDecoderGradients:
    def test_gradients_flow(self) -> None:
        dec = PointCloudDecoder(latent_dim=LATENT_DIM, m=M)
        z = torch.randn(2, LATENT_DIM)
        coarse, dense = dec(z)
        loss = coarse.sum() + dense.sum()
        loss.backward()
        for name, param in dec.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
