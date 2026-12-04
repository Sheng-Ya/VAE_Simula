"""Tests for configs.train_config.

Verifies that TrainConfig:
- Is importable from configs.train_config.
- Has correct default values for every field.
- Accepts and stores custom overrides.
- Is a dataclass (supports dataclasses.asdict).
"""

from __future__ import annotations

import dataclasses

import pytest

from configs.train_config import TrainConfig


class TestTrainConfigDefaults:
    """All default field values must match the documented spec."""

    @pytest.fixture
    def cfg(self) -> TrainConfig:
        return TrainConfig()

    def test_n_epochs_default(self, cfg) -> None:
        assert cfg.n_epochs == 100

    def test_batch_size_default(self, cfg) -> None:
        assert cfg.batch_size == 32

    def test_lr_default(self, cfg) -> None:
        assert cfg.lr == pytest.approx(1e-3)

    def test_m_default(self, cfg) -> None:
        assert cfg.m == 256

    def test_latent_dim_default(self, cfg) -> None:
        assert cfg.latent_dim == 16

    def test_n_sub_points_default(self, cfg) -> None:
        assert cfg.n_sub_points == 64

    def test_alpha_end_default(self, cfg) -> None:
        assert cfg.alpha_end == pytest.approx(1.0)

    def test_alpha_warmup_default(self, cfg) -> None:
        assert cfg.alpha_warmup == 40

    def test_cycle_steps_default(self, cfg) -> None:
        assert cfg.cycle_steps == 25

    def test_beta_max_default(self, cfg) -> None:
        assert cfg.beta_max == pytest.approx(0.2)

    def test_dcd_alpha_default(self, cfg) -> None:
        # 0.004 (not the 0.10 unit-scale library default): atlas coords are in
        # mm, where 0.10 saturates DCD's distance term. See reconstruction notes.
        assert cfg.dcd_alpha == pytest.approx(0.004)

    def test_dataset_length_default(self, cfg) -> None:
        assert cfg.dataset_length == 4000

    def test_seed_default(self, cfg) -> None:
        assert cfg.seed == 0

    def test_device_default(self, cfg) -> None:
        assert cfg.device == "cpu"

    def test_log_every_default(self, cfg) -> None:
        assert cfg.log_every == 10


class TestTrainConfigOverrides:
    """Custom values must override defaults."""

    def test_custom_n_epochs(self) -> None:
        assert TrainConfig(n_epochs=5).n_epochs == 5

    def test_custom_lr(self) -> None:
        assert TrainConfig(lr=1e-4).lr == pytest.approx(1e-4)

    def test_custom_device(self) -> None:
        assert TrainConfig(device="cuda").device == "cuda"


class TestTrainConfigIsDataclass:
    """TrainConfig must be a proper dataclass."""

    def test_is_dataclass(self) -> None:
        assert dataclasses.is_dataclass(TrainConfig)

    def test_asdict_returns_dict(self) -> None:
        result = dataclasses.asdict(TrainConfig())
        assert isinstance(result, dict)
        assert "n_epochs" in result


class TestTrainConfigValidation:
    """Inconsistent label / budget / schedule settings fail at construction."""

    def test_rejects_unknown_beta_schedule(self) -> None:
        with pytest.raises(ValueError, match="beta_schedule"):
            TrainConfig(beta_schedule="cosine")

    def test_rejects_three_labels_without_merge(self) -> None:
        # Would silently drop EPI (label 4) from the loss.
        with pytest.raises(ValueError, match="substructure_labels"):
            TrainConfig(substructure_labels=(1.0, 2.0, 3.0))

    def test_rejects_budget_count_mismatch(self) -> None:
        with pytest.raises(ValueError, match="m_per_sub"):
            TrainConfig(merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
                        m_per_sub=(94, 108, 8, 147))

    def test_accepts_three_label_recipe(self) -> None:
        TrainConfig(merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
                    m_per_sub=(94, 113, 147), beta_schedule="linear")
