"""Tests for datasets.point_cloud_dataset.

Structural coverage:
  - PointCloudDataset.__init__, __len__, __getitem__
  - coupled (ED, ES) pair return contract
  - score pre-sampling and reproducibility
  - downsampling
  - DataLoader integration
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent.parent / "data"
STRUCTURAL_LABELS = frozenset({1, 2, 3, 4})
N_STRUCTURAL = 5660  # LV(1500) + RV(1724) + RVFW(78) + EPI(2358) per phase
N_DOWNSAMPLE = 512
DATASET_LENGTH = 10  # small epoch size used in all fixtures


# ---------------------------------------------------------------------------
# Dataset fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset():
    """Default dataset: no downsampling, length=10, seed=0."""
    return PointCloudDataset(DATA_DIR, length=DATASET_LENGTH, seed=0)


@pytest.fixture(scope="module")
def dataset_downsampled():
    """Dataset with downsampling to N_DOWNSAMPLE points."""
    return PointCloudDataset(
        DATA_DIR, length=DATASET_LENGTH, n_points=N_DOWNSAMPLE, seed=0
    )


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------


class TestItemShape:
    def test_returns_tuple(self, dataset):
        """Each item must be a tuple of two tensors."""
        item = dataset[0]
        assert isinstance(item, tuple) and len(item) == 2

    def test_ed_shape(self, dataset):
        """ED tensor must have shape (4, N_STRUCTURAL)."""
        ed, _ = dataset[0]
        assert ed.shape == (4, N_STRUCTURAL)

    def test_es_shape(self, dataset):
        """ES tensor must have shape (4, N_STRUCTURAL)."""
        _, es = dataset[0]
        assert es.shape == (4, N_STRUCTURAL)

    def test_downsampled_shapes(self, dataset_downsampled):
        """Downsampled dataset returns two (4, n_points) tensors."""
        ed, es = dataset_downsampled[0]
        assert ed.shape == (4, N_DOWNSAMPLE)
        assert es.shape == (4, N_DOWNSAMPLE)

    def test_downsample_keeps_ed_es_pairing(self, dataset, dataset_downsampled):
        """ED and ES are downsampled with one index set, so the node pairs match.

        Each downsampled ED column must sit at the same full-cloud node as the
        ES column beside it.
        """
        ed_full, es_full = dataset[0]
        ed, es = dataset_downsampled[0]
        node = (ed[:3, :, None] == ed_full[:3, None, :]).all(0).float().argmax(1)
        torch.testing.assert_close(es, es_full[:, node])

    def test_is_float32(self, dataset):
        """Both tensors must be float32 for GPU compatibility."""
        ed, es = dataset[0]
        assert ed.dtype == torch.float32
        assert es.dtype == torch.float32


class TestCache:
    """cache=True must be a transparent speed optimisation: identical output."""

    def test_cached_matches_uncached(self):
        """Cached tensors are bit-identical to freshly generated ones."""
        raw = PointCloudDataset(DATA_DIR, length=DATASET_LENGTH, seed=0, cache=False)
        cached = PointCloudDataset(DATA_DIR, length=DATASET_LENGTH, seed=0, cache=True)
        for i in range(len(raw)):
            r_ed, r_es = raw[i]
            c_ed, c_es = cached[i]
            assert torch.equal(r_ed, c_ed)
            assert torch.equal(r_es, c_es)

    def test_cache_populated_only_when_enabled(self):
        """cache=True fills the store; cache=False leaves it None."""
        cached = PointCloudDataset(DATA_DIR, length=DATASET_LENGTH, seed=0, cache=True)
        assert cached._cache is not None and len(cached._cache) == DATASET_LENGTH
        raw = PointCloudDataset(DATA_DIR, length=DATASET_LENGTH, seed=0, cache=False)
        assert raw._cache is None

    def test_parallel_cache_matches_serial(self):
        """The multi-process cache build must be bit-identical to the serial one."""
        serial = PointCloudDataset(
            DATA_DIR, length=DATASET_LENGTH, seed=0, cache=True, cache_workers=0
        )
        parallel = PointCloudDataset(
            DATA_DIR, length=DATASET_LENGTH, seed=0, cache=True, cache_workers=2
        )
        for i in range(len(serial)):
            s_ed, s_es = serial[i]
            p_ed, p_es = parallel[i]
            assert torch.equal(s_ed, p_ed)
            assert torch.equal(s_es, p_es)


# ---------------------------------------------------------------------------
# Channel semantics tests
# ---------------------------------------------------------------------------


class TestChannelSemantics:
    def test_ed_xyz_channels_are_finite(self, dataset):
        """ED channels 0-2 (x, y, z) contain finite values."""
        ed, _ = dataset[0]
        assert torch.isfinite(ed[:3]).all()

    def test_es_xyz_channels_are_finite(self, dataset):
        """ES channels 0-2 (x, y, z) contain finite values."""
        _, es = dataset[0]
        assert torch.isfinite(es[:3]).all()

    def test_label_channel_contains_only_structural(self, dataset):
        """Channel 3 must only contain label values in {1, 2, 3, 4}."""
        ed, es = dataset[0]
        for tensor in (ed, es):
            unique_labels = tensor[3].unique().long().tolist()
            assert all(lbl in STRUCTURAL_LABELS for lbl in unique_labels)

    def test_no_valve_labels_across_all_items(self, dataset):
        """No sample must contain valve-region labels (5–8)."""
        for i in range(len(dataset)):
            ed, es = dataset[i]
            assert (ed[3] <= 4).all(), (
                f"ED item {i} contains labels outside structural set"
            )
            assert (es[3] <= 4).all(), (
                f"ES item {i} contains labels outside structural set"
            )

    def test_all_four_structural_regions_present(self, dataset):
        """Both phases contain all four structural region labels."""
        ed, es = dataset[0]
        assert set(ed[3].unique().long().tolist()) == STRUCTURAL_LABELS
        assert set(es[3].unique().long().tolist()) == STRUCTURAL_LABELS

    def test_ed_and_es_differ(self, dataset):
        """ED and ES shapes from the same score vector must differ."""
        ed, es = dataset[0]
        assert not torch.allclose(ed[:3], es[:3]), (
            "ED and ES xyz coordinates must not be identical"
        )


# ---------------------------------------------------------------------------
# Dataset length and phase cycling tests
# ---------------------------------------------------------------------------


class TestDatasetLength:
    def test_length_equals_parameter(self, dataset):
        """len(dataset) must equal the length constructor argument."""
        assert len(dataset) == DATASET_LENGTH

    def test_index_zero_accessible(self, dataset):
        _ = dataset[0]

    def test_last_index_accessible(self, dataset):
        _ = dataset[len(dataset) - 1]

    def test_out_of_bounds_raises(self, dataset):
        with pytest.raises(IndexError):
            _ = dataset[len(dataset)]

    def test_negative_index_raises(self, dataset):
        with pytest.raises(IndexError):
            _ = dataset[-1]


# ---------------------------------------------------------------------------
# Score sampling tests
# ---------------------------------------------------------------------------


class TestScoreSampling:
    def test_scores_shape(self, dataset):
        """Pre-sampled scores array must be (length, n_modes)."""
        assert dataset._scores.shape[0] == DATASET_LENGTH
        assert dataset._scores.ndim == 2

    def test_scores_vary_across_samples(self, dataset):
        """Different indices must have different score vectors."""
        assert not np.allclose(dataset._scores[0], dataset._scores[1])

    def test_same_seed_produces_same_scores(self):
        """Two datasets with the same seed must have identical score arrays."""
        ds1 = PointCloudDataset(DATA_DIR, length=5, seed=42)
        ds2 = PointCloudDataset(DATA_DIR, length=5, seed=42)
        np.testing.assert_array_equal(ds1._scores, ds2._scores)

    def test_different_seeds_produce_different_scores(self):
        """Two datasets with different seeds must have different score arrays."""
        ds1 = PointCloudDataset(DATA_DIR, length=5, seed=0)
        ds2 = PointCloudDataset(DATA_DIR, length=5, seed=1)
        assert not np.allclose(ds1._scores, ds2._scores)

    def test_scores_have_unit_sd_per_mode(self):
        """Scores are in atlas SD units: every mode draws N(0, 1).

        Guards against re-scaling by sqrt(EXPLAINED) (percent of variance),
        which gave mode 0 an SD of ~5.7 and squashed the tail modes.
        """
        ds = PointCloudDataset(DATA_DIR, length=2000, seed=0)
        np.testing.assert_allclose(ds._scores.std(axis=0), 1.0, atol=0.1)

    @pytest.mark.parametrize("mode", [0, 1, 50])
    def test_unit_score_is_one_atlas_sd(self, dataset, mode):
        """A score of 1 in one mode equals the library's own +1 SD shape.

        Pins the ukb-atlas meaning of ``score`` (SD units, scaled by
        sqrt(LATENT)) that the N(0, 1) sampling relies on.
        """
        from ukb import atlas

        n_modes = dataset._scores.shape[1]
        score = np.zeros(n_modes)
        score[mode] = 1.0
        by_score = atlas.generate_points(filename=dataset._atlas_path, score=score)
        by_mode = atlas.generate_points(
            filename=dataset._atlas_path, mode=mode, std=1.0
        )
        np.testing.assert_allclose(by_score.ED, by_mode.ED, atol=1e-6)
        np.testing.assert_allclose(by_score.ES, by_mode.ES, atol=1e-6)


# ---------------------------------------------------------------------------
# DataLoader integration tests
# ---------------------------------------------------------------------------


class TestDataLoader:
    def test_batch_shape(self, dataset):
        """DataLoader must yield (ed_batch, es_batch) each of shape (B, 4, N_STRUCTURAL)."""
        loader = DataLoader(dataset, batch_size=4, shuffle=False)
        ed_batch, es_batch = next(iter(loader))
        assert ed_batch.shape == (4, 4, N_STRUCTURAL)
        assert es_batch.shape == (4, 4, N_STRUCTURAL)

    def test_downsampled_batch_shape(self, dataset_downsampled):
        """Downsampled DataLoader must yield two (B, 4, N_DOWNSAMPLE) batches."""
        loader = DataLoader(dataset_downsampled, batch_size=2, shuffle=False)
        ed_batch, es_batch = next(iter(loader))
        assert ed_batch.shape == (2, 4, N_DOWNSAMPLE)
        assert es_batch.shape == (2, 4, N_DOWNSAMPLE)
