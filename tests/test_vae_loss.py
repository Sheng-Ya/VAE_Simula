"""Tests for the VAE loss function and PointVAE model.

Covers:
- ``substructure_chamfer``: per-substructure Chamfer loss ``(B, 4, P, 3)``.
- ``vae_loss``: per-substructure reconstruction (coarse + alpha*dense) + KL.
- ``emd_loss``: Sinkhorn Earth Mover's Distance standalone function.
- ``PointVAE``: full forward pass shapes and gradient flow.
"""

from __future__ import annotations

import pytest
import torch

from models.loss import (
    chamfer_distance,
    density_weighted_chamfer_distance,
    emd_loss,
    substructure_chamfer,
    vae_loss,
)
from models.vae import PointVAE

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_SUBSTRUCTURES: int = 4
N_POINTS: int = 5660   # total encoder input points (B, 4, N_POINTS)
P_SUB: int = 64        # per-substructure target points (small for speed)
LATENT_DIM: int = 16
M: int = 16            # small m for speed
BATCH: int = 2


# ---------------------------------------------------------------------------
# substructure_chamfer: unit tests
# ---------------------------------------------------------------------------


class TestSubstructureChamfer:
    """substructure_chamfer(pred, target) where both have shape (B, 4, P, 3)."""

    @pytest.fixture
    def clouds(self):
        pred = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        target = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        return pred, target

    def test_returns_scalar(self, clouds) -> None:
        assert substructure_chamfer(*clouds).ndim == 0

    def test_returns_float32(self, clouds) -> None:
        assert substructure_chamfer(*clouds).dtype == torch.float32

    def test_non_negative(self, clouds) -> None:
        assert substructure_chamfer(*clouds).item() >= 0.0

    def test_identical_clouds_near_zero(self) -> None:
        pts = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        assert substructure_chamfer(pts, pts).item() < 1e-5

    def test_gradients_flow(self) -> None:
        pred = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3, requires_grad=True)
        target = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        substructure_chamfer(pred, target).backward()
        assert pred.grad is not None

    def test_larger_offset_gives_larger_loss(self) -> None:
        pts = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        near = pts + 0.01
        far = pts + 10.0
        assert substructure_chamfer(near, pts) < substructure_chamfer(far, pts)


class TestDensityWeightedChamfer:
    """density_weighted_chamfer_distance(pred, target): (B, P, 3), (B, Q, 3)."""

    def test_returns_nonneg_scalar(self) -> None:
        pred = torch.randn(BATCH, P_SUB, 3)
        target = torch.randn(BATCH, P_SUB, 3)
        out = density_weighted_chamfer_distance(pred, target)
        assert out.ndim == 0 and out.item() >= 0.0

    def test_gradients_flow(self) -> None:
        pred = torch.randn(BATCH, P_SUB, 3, requires_grad=True)
        target = torch.randn(BATCH, P_SUB, 3)
        density_weighted_chamfer_distance(pred, target).backward()
        assert pred.grad is not None

    def test_power_zero_reduces_to_plain_chamfer(self) -> None:
        # power=0 -> uniform weights -> identical to symmetric Chamfer.
        pred = torch.randn(BATCH, P_SUB, 3)
        target = torch.randn(BATCH, 48, 3)
        dwc = density_weighted_chamfer_distance(pred, target, power=0.0)
        cd = chamfer_distance(pred, target)
        assert torch.allclose(dwc, cd, atol=1e-5)

    def test_upweights_sparse_point(self) -> None:
        # Target: a tight dense cluster + one far, isolated (sparse) point.
        # Pred covers only the cluster, so it misses the sparse outlier. The
        # inverse-density weighting must penalise that miss MORE than a plain
        # mean would (the outlier's error dominates once up-weighted).
        cluster = torch.randn(1, 60, 3) * 0.1
        outlier = torch.tensor([[[50.0, 0.0, 0.0]]])
        target = torch.cat([cluster, outlier], dim=1)  # (1, 61, 3)
        pred = cluster.clone()                          # covers cluster, not outlier
        weighted = density_weighted_chamfer_distance(pred, target, radius=5.0, power=1.0)
        plain = chamfer_distance(pred, target)
        assert weighted.item() > plain.item()


# ---------------------------------------------------------------------------
# vae_loss: unit tests  (per-substructure signature)
#
# Signature: vae_loss(coarse, dense, target, mu, logvar,
#                     alpha=1.0, kl_weight=1.0) -> scalar
# Formula:   L_recon = sum_i[ chamfer(coarse_i, target_i)
#                             + alpha * chamfer(dense_i, target_i) ]
#            L = L_recon + kl_weight * KL(q||p)
# ---------------------------------------------------------------------------


class TestVaeLossShape:
    """vae_loss must return a scalar given per-substructure inputs."""

    @pytest.fixture
    def dummy_inputs(self):
        coarse = torch.randn(BATCH, N_SUBSTRUCTURES, M, 3)
        dense = torch.randn(BATCH, N_SUBSTRUCTURES, M * 16, 3)
        target = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        mu = torch.zeros(BATCH, LATENT_DIM)
        logvar = torch.zeros(BATCH, LATENT_DIM)
        return coarse, dense, target, mu, logvar

    def test_returns_scalar(self, dummy_inputs) -> None:
        assert vae_loss(*dummy_inputs).ndim == 0

    def test_returns_float32(self, dummy_inputs) -> None:
        assert vae_loss(*dummy_inputs).dtype == torch.float32

    def test_non_negative(self, dummy_inputs) -> None:
        assert vae_loss(*dummy_inputs).item() >= 0.0


class TestVaeLossKl:
    """KL term is zero when mu=0 and logvar=0 (unit Gaussian posterior)."""

    def _make_inputs(self, mu_val: float = 0.0):
        coarse = torch.randn(BATCH, N_SUBSTRUCTURES, M, 3)
        dense = torch.randn(BATCH, N_SUBSTRUCTURES, M * 16, 3)
        target = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        mu = torch.full((BATCH, LATENT_DIM), mu_val)
        logvar = torch.zeros(BATCH, LATENT_DIM)
        return coarse, dense, target, mu, logvar

    def test_kl_zero_for_unit_gaussian(self) -> None:
        """KL(N(0,1) || N(0,1)) = 0; kl_weight should make no difference."""
        inputs = self._make_inputs(mu_val=0.0)
        loss_with = vae_loss(*inputs, kl_weight=1.0)
        loss_without = vae_loss(*inputs, kl_weight=0.0)
        assert torch.isclose(loss_with, loss_without, atol=1e-5)

    def test_kl_weight_scales_kl_term(self) -> None:
        """Higher kl_weight must produce a higher or equal loss when KL > 0."""
        inputs = self._make_inputs(mu_val=1.0)  # non-zero mu → KL > 0
        loss_low = vae_loss(*inputs, kl_weight=0.0)
        loss_high = vae_loss(*inputs, kl_weight=1.0)
        assert loss_high.item() >= loss_low.item()


class TestVaeLossAlpha:
    """alpha controls the weight of the dense reconstruction term."""

    def _make_inputs(self, dense_offset: float):
        coarse = torch.zeros(BATCH, N_SUBSTRUCTURES, M, 3)
        dense = torch.zeros(BATCH, N_SUBSTRUCTURES, M * 16, 3) + dense_offset
        target = torch.zeros(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        mu = torch.zeros(BATCH, LATENT_DIM)
        logvar = torch.zeros(BATCH, LATENT_DIM)
        return coarse, dense, target, mu, logvar

    def test_alpha_zero_ignores_dense_term(self) -> None:
        """alpha=0 should not count the dense Chamfer; alpha=1 should add it."""
        inputs = self._make_inputs(dense_offset=100.0)
        loss_no_dense = vae_loss(*inputs, alpha=0.0, kl_weight=0.0)
        loss_yes_dense = vae_loss(*inputs, alpha=1.0, kl_weight=0.0)
        assert loss_yes_dense.item() > loss_no_dense.item()

    def test_higher_alpha_increases_loss_when_dense_bad(self) -> None:
        inputs = self._make_inputs(dense_offset=10.0)
        loss_low = vae_loss(*inputs, alpha=0.1, kl_weight=0.0)
        loss_high = vae_loss(*inputs, alpha=5.0, kl_weight=0.0)
        assert loss_high.item() > loss_low.item()


class TestVaeLossGradient:
    """Gradients must flow through vae_loss to coarse, dense, mu, and logvar."""

    def test_gradients_flow(self) -> None:
        coarse = torch.randn(BATCH, N_SUBSTRUCTURES, M, 3, requires_grad=True)
        dense = torch.randn(BATCH, N_SUBSTRUCTURES, M * 16, 3, requires_grad=True)
        target = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        mu = torch.zeros(BATCH, LATENT_DIM, requires_grad=True)
        logvar = torch.zeros(BATCH, LATENT_DIM, requires_grad=True)
        vae_loss(coarse, dense, target, mu, logvar).backward()
        assert coarse.grad is not None
        assert dense.grad is not None
        assert mu.grad is not None
        assert logvar.grad is not None


# ---------------------------------------------------------------------------
# PointVAE: integration tests
# ---------------------------------------------------------------------------


class TestPointVAEForward:
    """PointVAE.forward must return (coarse, dense, mu, logvar) with new shapes."""

    @pytest.fixture(scope="class")
    def vae(self) -> PointVAE:
        return PointVAE(n_points=N_POINTS, latent_dim=LATENT_DIM, m=M)

    @pytest.fixture(scope="class")
    def outputs(self, vae: PointVAE):
        x = torch.randn(BATCH, 4, N_POINTS)
        with torch.no_grad():
            return vae(x)

    def test_returns_four_tensors(self, outputs) -> None:
        assert len(outputs) == 4

    def test_coarse_shape(self, outputs) -> None:
        coarse, dense, mu, logvar = outputs
        assert coarse.shape == (BATCH, N_SUBSTRUCTURES, M, 3)

    def test_dense_shape(self, outputs) -> None:
        coarse, dense, mu, logvar = outputs
        assert dense.shape == (BATCH, N_SUBSTRUCTURES, M * 16, 3)

    def test_mu_shape(self, outputs) -> None:
        coarse, dense, mu, logvar = outputs
        assert mu.shape == (BATCH, LATENT_DIM)

    def test_logvar_shape(self, outputs) -> None:
        coarse, dense, mu, logvar = outputs
        assert logvar.shape == (BATCH, LATENT_DIM)

    def test_no_nan(self, outputs) -> None:
        for t in outputs:
            assert not torch.isnan(t).any()


class TestPointVAEGradients:
    def test_end_to_end_gradient_flow(self) -> None:
        vae = PointVAE(n_points=N_POINTS, latent_dim=LATENT_DIM, m=M)
        x = torch.randn(BATCH, 4, N_POINTS)
        target = torch.randn(BATCH, N_SUBSTRUCTURES, P_SUB, 3)
        coarse, dense, mu, logvar = vae(x)
        loss = vae_loss(coarse, dense, target, mu, logvar)
        loss.backward()
        for name, param in vae.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


class TestPointVAECrispnessLevers:
    """Per-substructure budgets (#2) and coordinate normalization (#3)."""

    M_LIST = (10, 12, 4, 14)

    def test_budgets_return_lists_with_sizes(self) -> None:
        vae = PointVAE(n_points=N_POINTS, latent_dim=LATENT_DIM, m=self.M_LIST)
        x = torch.randn(BATCH, 4, N_POINTS)
        with torch.no_grad():
            coarse, dense, mu, logvar = vae(x)
        assert isinstance(dense, list) and len(dense) == N_SUBSTRUCTURES
        for i, m_i in enumerate(self.M_LIST):
            assert dense[i].shape == (BATCH, m_i * 16, 3)

    def test_normalize_returns_mm_scale_tensors(self) -> None:
        # Build an input at ~100 mm scale; normalized model must rescale back.
        vae = PointVAE(n_points=N_POINTS, latent_dim=LATENT_DIM, m=M, normalize=True)
        vae.eval()
        xyz = torch.randn(BATCH, 3, N_POINTS) * 40.0
        label = torch.randint(1, 5, (BATCH, 1, N_POINTS)).float()
        x = torch.cat([xyz, label], dim=1)
        with torch.no_grad():
            coarse, dense, _, _ = vae(x)
        assert dense.shape == (BATCH, N_SUBSTRUCTURES, M * 16, 3)
        assert not torch.isnan(dense).any()
        # Output should be back in ~mm scale, not unit scale.
        assert dense.abs().max() > 5.0

    def test_normalize_scales_to_unit_rms_radius(self) -> None:
        # D3: the encoder sees each heart centred and at unit RMS radius (the old
        # farthest-point scaling gives an RMS radius well below 1).
        vae = PointVAE(n_points=N_POINTS, latent_dim=LATENT_DIM, m=M, normalize=True).eval()
        seen = {}
        vae.encoder.register_forward_pre_hook(lambda mod, args: seen.update(x=args[0]))
        xyz = torch.randn(BATCH, 3, N_POINTS) * 40.0 + 15.0
        label = torch.randint(1, 5, (BATCH, 1, N_POINTS)).float()
        with torch.no_grad():
            vae(torch.cat([xyz, label], dim=1))
        enc_xyz = seen["x"][:, :3, :]
        rms = enc_xyz.pow(2).sum(dim=1).mean(dim=1).sqrt()
        assert torch.allclose(rms, torch.ones(BATCH), atol=1e-5)
        assert torch.allclose(enc_xyz.mean(dim=2), torch.zeros(BATCH, 3), atol=1e-5)
        assert torch.equal(seen["x"][:, 3:, :], label)

    def test_normalize_plus_budgets_gradient_flow(self) -> None:
        vae = PointVAE(
            n_points=N_POINTS, latent_dim=LATENT_DIM, m=self.M_LIST, normalize=True
        )
        xyz = torch.randn(BATCH, 3, N_POINTS) * 40.0
        label = torch.randint(1, 5, (BATCH, 1, N_POINTS)).float()
        x = torch.cat([xyz, label], dim=1)
        coarse, dense, mu, logvar = vae(x)
        (sum(d.sum() for d in dense) + mu.sum()).backward()
        for name, param in vae.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"


# ---------------------------------------------------------------------------
# emd_loss: unit tests
# Use small point clouds (P=Q=64) to keep O(P*Q) Sinkhorn tractable.
# ---------------------------------------------------------------------------

EMD_P: int = 64  # small pred cloud for speed


class TestEmdLossShape:
    """emd_loss must return a scalar."""

    @pytest.fixture
    def clouds(self):
        return torch.randn(BATCH, EMD_P, 3), torch.randn(BATCH, EMD_P, 3)

    def test_returns_scalar(self, clouds) -> None:
        assert emd_loss(*clouds).ndim == 0

    def test_returns_float32(self, clouds) -> None:
        assert emd_loss(*clouds).dtype == torch.float32

    def test_non_negative(self, clouds) -> None:
        assert emd_loss(*clouds).item() >= 0.0


class TestEmdLossProperties:
    """Geometric properties of EMD."""

    def test_identical_clouds_near_zero(self) -> None:
        # Regularised OT is not exactly zero for identical clouds—the
        # entropy term spreads the transport plan—but should be small.
        pts = torch.randn(2, EMD_P, 3)
        assert emd_loss(pts, pts).item() < 0.02

    def test_symmetric(self) -> None:
        """EMD(pred, target) ≈ EMD(target, pred) for equal-sized clouds."""
        a = torch.randn(2, EMD_P, 3)
        b = torch.randn(2, EMD_P, 3)
        # Sinkhorn alternating updates introduce minor asymmetry; use atol=1e-2.
        assert torch.isclose(emd_loss(a, b), emd_loss(b, a), atol=1e-2)

    def test_larger_offset_gives_larger_loss(self) -> None:
        pts = torch.randn(2, EMD_P, 3)
        near = pts + 0.01
        far = pts + 10.0
        assert emd_loss(near, pts).item() < emd_loss(far, pts).item()

    def test_gradient_flows(self) -> None:
        pred = torch.randn(2, EMD_P, 3, requires_grad=True)
        target = torch.randn(2, EMD_P, 3)
        emd_loss(pred, target).backward()
        assert pred.grad is not None


# ---------------------------------------------------------------------------
# chamfer_distance: no-grad NN search and unbiased subsampling
# ---------------------------------------------------------------------------


def _dense_min_chamfer(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The original formulation: autograd through the full (B, P, Q) min."""
    d = torch.cdist(pred, target) ** 2
    return (d.min(dim=2).values.mean(dim=1) + d.min(dim=1).values.mean(dim=1)).mean()


class TestChamferDistanceExactness:
    def _clouds(self):
        g = torch.Generator().manual_seed(0)
        pred = (30 * torch.randn(3, 50, 3, generator=g, dtype=torch.float64)).requires_grad_()
        target = 30 * torch.randn(3, 70, 3, generator=g, dtype=torch.float64)
        return pred, target

    def test_matches_dense_min_value_and_gradient(self) -> None:
        pred, target = self._clouds()
        fast = chamfer_distance(pred, target)
        (g_fast,) = torch.autograd.grad(fast, pred)
        ref = _dense_min_chamfer(pred, target)
        (g_ref,) = torch.autograd.grad(ref, pred)
        assert torch.allclose(fast, ref, rtol=1e-10)
        assert torch.allclose(g_fast, g_ref, rtol=1e-8, atol=1e-12)

    def test_n_sample_covering_all_points_is_exact(self) -> None:
        pred, target = self._clouds()
        assert torch.allclose(chamfer_distance(pred, target, n_sample=1000),
                              chamfer_distance(pred, target), rtol=1e-10)

    def test_subsampled_loss_is_unbiased(self) -> None:
        # Averaging 4000 draws of an 8-of-50/70 subsample must recover the exact
        # loss. Subsampling the *searched* cloud would inflate it far beyond 3%.
        pred, target = self._clouds()
        pred = pred.detach()
        torch.manual_seed(0)
        draws = torch.stack([chamfer_distance(pred, target, n_sample=8) for _ in range(4000)])
        exact = chamfer_distance(pred, target)
        assert abs(draws.mean() - exact) / exact < 0.03
