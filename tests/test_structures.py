"""Smoke tests for the TrainingHistory TypedDict.

Covers:
- Instantiation with all required keys.
- Type-correctness of list values.
- Empty-list edge case.
"""

from __future__ import annotations

from utils.structures import TrainingHistory


class TestTrainingHistory:
    """TrainingHistory TypedDict — per-epoch loss tracking structure."""

    def test_can_instantiate(self) -> None:
        hist: TrainingHistory = {
            "train_epochs": [1, 2, 3],
            "train_recon": [0.5, 0.4, 0.3],
            "train_kl": [0.1, 0.1, 0.1],
            "train_loss": [0.6, 0.5, 0.4],
            "val_epochs": [1, 2, 3],
            "val_recon": [0.6, 0.5, 0.4],
            "val_kl": [0.1, 0.1, 0.1],
            "val_loss": [0.7, 0.6, 0.5],
        }
        assert isinstance(hist, dict)
        assert len(hist) == 8

    def test_epochs_are_ints(self) -> None:
        hist: TrainingHistory = {
            "train_epochs": [1, 2],
            "train_recon": [0.5, 0.4],
            "train_kl": [0.1, 0.1],
            "train_loss": [0.6, 0.5],
            "val_epochs": [1, 2],
            "val_recon": [0.6, 0.5],
            "val_kl": [0.1, 0.1],
            "val_loss": [0.7, 0.6],
        }
        for epoch_val in hist["train_epochs"]:
            assert isinstance(epoch_val, int)
        for epoch_val in hist["val_epochs"]:
            assert isinstance(epoch_val, int)

    def test_float_values(self) -> None:
        hist: TrainingHistory = {
            "train_epochs": [1],
            "train_recon": [0.5],
            "train_kl": [0.1],
            "train_loss": [0.6],
            "val_epochs": [1],
            "val_recon": [0.6],
            "val_kl": [0.1],
            "val_loss": [0.7],
        }
        key_list = [
            "train_recon",
            "train_kl",
            "train_loss",
            "val_recon",
            "val_kl",
            "val_loss",
        ]
        for key in key_list:
            for val in hist[key]:
                assert isinstance(val, (float, int)), f"{key} contains non-float: {val}"

    def test_empty_lists_valid(self) -> None:
        hist: TrainingHistory = {
            "train_epochs": [],
            "train_recon": [],
            "train_kl": [],
            "train_loss": [],
            "val_epochs": [],
            "val_recon": [],
            "val_kl": [],
            "val_loss": [],
        }
        assert len(hist["train_epochs"]) == 0
        assert len(hist["train_loss"]) == 0
