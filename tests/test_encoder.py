"""Tests for the point cloud encoder and ConvBlock.

Covers output shapes, dtypes, and basic sanity checks for:
- ``ConvBlock``: 1D conv + batch norm + ReLU building block.
- ``PointCloudEncoder``: PointNet-style encoder that maps ``(B, 4, N)``
  inputs to ``(mu, logvar)`` pairs of shape ``(B, latent_dim)``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from models.blocks import ConvBlock
from models.encoder import PointCloudEncoder

# ---------------------------------------------------------------------------
# Constants matching the dataset output
# ---------------------------------------------------------------------------

N_POINTS: int = 5660
LATENT_DIM: int = 16
BATCH: int = 4


# ---------------------------------------------------------------------------
# ConvBlock
# ---------------------------------------------------------------------------


class TestConvBlock:
    """ConvBlock: Conv1d -> BatchNorm1d -> ReLU building block."""

    def test_output_shape(self) -> None:
        block = ConvBlock(4, 64)
        x = torch.randn(2, 4, 100)
        out = block(x)
        assert out.shape == (2, 64, 100)

    def test_output_dtype_float32(self) -> None:
        block = ConvBlock(4, 64)
        x = torch.randn(2, 4, 50)
        out = block(x)
        assert out.dtype == torch.float32

    def test_output_non_negative(self) -> None:
        """ReLU activation must produce non-negative outputs."""
        block = ConvBlock(4, 64)
        x = torch.randn(2, 4, 50)
        out = block(x)
        assert (out >= 0).all()

    def test_channel_transformation(self) -> None:
        """Output channel count equals the specified out_channels."""
        block = ConvBlock(8, 128)
        x = torch.randn(3, 8, 200)
        out = block(x)
        assert out.shape[1] == 128

    def test_sequence_length_preserved(self) -> None:
        block = ConvBlock(4, 64)
        x = torch.randn(2, 4, 73)
        out = block(x)
        assert out.shape[2] == 73


# ---------------------------------------------------------------------------
# PointCloudEncoder
# ---------------------------------------------------------------------------


class TestEncoderOutputShape:
    """PointCloudEncoder must map (B, 4, N) -> mu (B, D), logvar (B, D)."""

    @pytest.fixture(scope="class")
    def encoder(self) -> PointCloudEncoder:
        return PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)

    @pytest.fixture(scope="class")
    def outputs(self, encoder: PointCloudEncoder):
        x = torch.randn(BATCH, 4, N_POINTS)
        with torch.no_grad():
            return encoder(x)

    def test_returns_two_tensors(self, outputs) -> None:
        assert len(outputs) == 2

    def test_mu_shape(self, outputs) -> None:
        mu, _ = outputs
        assert mu.shape == (BATCH, LATENT_DIM)

    def test_logvar_shape(self, outputs) -> None:
        _, logvar = outputs
        assert logvar.shape == (BATCH, LATENT_DIM)

    def test_mu_dtype(self, outputs) -> None:
        mu, _ = outputs
        assert mu.dtype == torch.float32

    def test_logvar_dtype(self, outputs) -> None:
        _, logvar = outputs
        assert logvar.dtype == torch.float32

    def test_no_nan_in_mu(self, outputs) -> None:
        mu, _ = outputs
        assert not torch.isnan(mu).any()

    def test_no_nan_in_logvar(self, outputs) -> None:
        _, logvar = outputs
        assert not torch.isnan(logvar).any()


class TestEncoderBatchInvariance:
    """Encoder must work for different batch sizes."""

    @pytest.fixture(scope="class")
    def encoder(self) -> PointCloudEncoder:
        return PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)

    @pytest.mark.parametrize("batch_size", [1, 2, 8])
    def test_variable_batch_size(self, encoder, batch_size: int) -> None:
        x = torch.randn(batch_size, 4, N_POINTS)
        with torch.no_grad():
            mu, logvar = encoder(x)
        assert mu.shape == (batch_size, LATENT_DIM)
        assert logvar.shape == (batch_size, LATENT_DIM)


class TestEncoderLatentDim:
    """latent_dim parameter must control output size."""

    @pytest.mark.parametrize("latent_dim", [8, 16, 32])
    def test_latent_dim_parameter(self, latent_dim: int) -> None:
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=latent_dim)
        x = torch.randn(2, 4, N_POINTS)
        with torch.no_grad():
            mu, logvar = enc(x)
        assert mu.shape == (2, latent_dim)
        assert logvar.shape == (2, latent_dim)


class TestEncoderGradients:
    """Gradients must flow through the encoder."""

    def test_gradients_flow(self) -> None:
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        x = torch.randn(2, 4, N_POINTS, requires_grad=False)
        mu, logvar = enc(x)
        loss = mu.sum() + logvar.sum()
        loss.backward()
        for name, param in enc.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# Residual connection tests (FR-1)
# ---------------------------------------------------------------------------


class TestEncoderResidualConnection:
    """Encoder must replace skip-pool/unpool with a learnable residual Conv1d."""

    def test_residual_proj_exists(self) -> None:
        """residual_proj attribute must exist and be an nn.Conv1d."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        assert hasattr(enc, "residual_proj"), "PointCloudEncoder missing 'residual_proj'"
        assert isinstance(enc.residual_proj, nn.Conv1d)

    def test_residual_proj_kernel_size_1(self) -> None:
        """Residual projection must use kernel_size=1."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        assert enc.residual_proj.kernel_size == (1,)

    def test_residual_proj_in_channels(self) -> None:
        """Residual projection must accept 4 input channels (x, y, z, label)."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        assert enc.residual_proj.in_channels == 4

    def test_residual_proj_out_channels(self) -> None:
        """Residual projection must output 256 channels to match conv1 output."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        assert enc.residual_proj.out_channels == 256

    def test_no_point_pool_attribute(self) -> None:
        """Skip-pooling attributes must be removed from the encoder."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        assert not hasattr(enc, "point_pool"), "point_pool should not exist"
        assert not hasattr(enc, "point_unpool"), "point_unpool should not exist"

    def test_output_shape_unchanged(self) -> None:
        """Output shapes (B, latent_dim) must be unchanged after refactor."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        x = torch.randn(BATCH, 4, N_POINTS)
        with torch.no_grad():
            mu, logvar = enc(x)
        assert mu.shape == (BATCH, LATENT_DIM)
        assert logvar.shape == (BATCH, LATENT_DIM)

    def test_gradient_flows_through_residual_proj(self) -> None:
        """Backprop must produce non-zero gradients in residual_proj.weight."""
        enc = PointCloudEncoder(n_points=N_POINTS, latent_dim=LATENT_DIM)
        x = torch.randn(BATCH, 4, N_POINTS)
        mu, logvar = enc(x)
        (mu.sum() + logvar.sum()).backward()
        assert enc.residual_proj.weight.grad is not None
        assert enc.residual_proj.weight.grad.abs().sum().item() > 0
