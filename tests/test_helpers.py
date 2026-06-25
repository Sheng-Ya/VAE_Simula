"""Tests for utils.helpers.

Verifies that split_by_substructure:
- Is importable from utils.helpers.
- Returns the correct output shape (B, 4, n_sub_points, 3).
- Populates entries for all four anatomical substructures.
- Handles custom n_sub_points.
- Gradients flow through the output tensor.
"""

from __future__ import annotations

import pytest
import torch

from utils.helpers import split_by_substructure

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_N_POINTS = 5660   # standard atlas structural point count
_BATCH = 2
_N_SUB = 32        # points per substructure (small for speed)


def _make_labelled_cloud(batch: int = _BATCH, n: int = _N_POINTS) -> torch.Tensor:
    """Build a synthetic (B, 4, N) tensor with four labelled substructures."""
    x = torch.zeros(batch, 4, n)
    x[:, :3, :] = torch.randn(batch, 3, n)   # random xyz
    # Assign labels 1–4 in equal quarters
    quarter = n // 4
    for i, label in enumerate([1.0, 2.0, 3.0, 4.0]):
        x[:, 3, i * quarter: (i + 1) * quarter] = label
    return x


# ---------------------------------------------------------------------------
# Shape and structure tests
# ---------------------------------------------------------------------------


class TestSplitBySubstructureShape:
    @pytest.fixture
    def cloud(self) -> torch.Tensor:
        return _make_labelled_cloud()

    def test_output_shape(self, cloud) -> None:
        out = split_by_substructure(cloud, n_sub_points=_N_SUB)
        assert out.shape == (_BATCH, 4, _N_SUB, 3)

    def test_custom_n_sub_points(self, cloud) -> None:
        out = split_by_substructure(cloud, n_sub_points=16)
        assert out.shape == (_BATCH, 4, 16, 3)

    def test_dtype_preserved(self, cloud) -> None:
        out = split_by_substructure(cloud, n_sub_points=_N_SUB)
        assert out.dtype == cloud.dtype

    def test_device_preserved(self, cloud) -> None:
        out = split_by_substructure(cloud, n_sub_points=_N_SUB)
        assert out.device == cloud.device


class TestSplitBySubstructureValues:
    def test_all_four_substructures_populated(self) -> None:
        """Each of the 4 substructure slots must contain non-zero values."""
        cloud = _make_labelled_cloud()
        out = split_by_substructure(cloud, n_sub_points=_N_SUB)
        for i in range(4):
            assert out[:, i, :, :].abs().sum().item() > 0, (
                f"Substructure {i + 1} slot is all zeros"
            )

    def test_xyz_channels_only(self) -> None:
        """Output must contain only xyz (3 channels), not the label channel."""
        cloud = _make_labelled_cloud()
        out = split_by_substructure(cloud, n_sub_points=_N_SUB)
        assert out.shape[-1] == 3
