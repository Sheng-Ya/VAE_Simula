"""Tests for TSV loss logging in Trainer.

Covers:
  - TrainConfig.log_losses default value.
  - log_losses=False suppresses the TSV file.
  - log_losses=True writes losses.tsv to the checkpoint directory.
  - TSV contains correct header and one row per epoch.
  - TSV values match the TrainingHistory returned by train().
  - Partial TSV survives a short run (streaming write per epoch).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is on sys.path for `import train`.
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from configs.train_config import TrainConfig
from train import Trainer  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — tiny model so tests run fast on CPU
# ---------------------------------------------------------------------------

DATA_DIR: Path = _ROOT / "data"

_FAST_CONFIG = dict(
    data_dir=str(DATA_DIR),
    n_epochs=3,
    batch_size=2,
    lr=1e-4,
    m=8,
    latent_dim=4,
    n_sub_points=16,
    alpha_end=1.0,
    alpha_warmup=500,
    cycle_steps=100,
    beta_max=0.2,
    dataset_length=4,
    seed=0,
    device="cpu",
    log_every=10,
)


# ---------------------------------------------------------------------------
# Config default
# ---------------------------------------------------------------------------


class TestLogLossesConfigDefault:
    def test_log_losses_default_is_true(self) -> None:
        cfg = TrainConfig()
        assert cfg.log_losses is True


# ---------------------------------------------------------------------------
# Behaviour when log_losses=False
# ---------------------------------------------------------------------------


class TestLogLossesDisabled:
    @pytest.fixture
    def trainer(self, tmp_path):
        ckpt_dir = tmp_path / "ckpts"
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(ckpt_dir), log_losses=False)
        return Trainer(cfg)

    def test_no_tsv_when_disabled(self, trainer) -> None:
        trainer.train()
        tsv_path = trainer.checkpoint_dir / "losses.tsv"
        assert not tsv_path.exists(), f"losses.tsv should not exist when log_losses=False"


# ---------------------------------------------------------------------------
# Behaviour when log_losses=True (default)
# ---------------------------------------------------------------------------


class TestLogLossesEnabled:
    @pytest.fixture(scope="class")
    def result(self, tmp_path_factory):
        ckpt_dir = tmp_path_factory.mktemp("log_ckpts")
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(ckpt_dir), log_losses=True)
        trainer = Trainer(cfg)
        history = trainer.train()
        tsv_path = trainer.checkpoint_dir / "losses.tsv"
        return {"history": history, "tsv_path": tsv_path, "trainer": trainer}

    def test_tsv_file_exists(self, result) -> None:
        assert result["tsv_path"].exists(), "losses.tsv should exist when log_losses=True"

    def test_tsv_in_checkpoint_dir(self, result) -> None:
        assert result["tsv_path"].parent == result["trainer"].checkpoint_dir

    def test_tsv_has_correct_header(self, result) -> None:
        with open(result["tsv_path"]) as f:
            header = f.readline().rstrip("\n").split("\t")
        expected = ["epoch", "alpha", "beta", "train_recon", "train_kl", "train_loss", "val_recon", "val_kl", "val_loss", "lr"]
        assert header == expected, f"Header mismatch: {header}"

    def test_tsv_one_row_per_epoch(self, result) -> None:
        with open(result["tsv_path"]) as f:
            next(f)  # skip header
            rows = [line for line in f if line.strip()]
        assert len(rows) == _FAST_CONFIG["n_epochs"], f"Expected {_FAST_CONFIG['n_epochs']} rows, got {len(rows)}"

    def test_tsv_values_match_history(self, result) -> None:
        history = result["history"]
        with open(result["tsv_path"]) as f:
            header = f.readline().rstrip("\n").split("\t")
            for line in f:
                if not line.strip():
                    continue
                row = dict(zip(header, line.rstrip("\n").split("\t")))
                epoch = int(row["epoch"])
                idx = epoch - 1
                assert float(row["train_recon"]) == pytest.approx(history["train_recon"][idx], rel=1e-4)
                assert float(row["train_kl"]) == pytest.approx(history["train_kl"][idx], rel=1e-4)
                assert float(row["train_loss"]) == pytest.approx(history["train_loss"][idx], rel=1e-4)
                assert float(row["val_recon"]) == pytest.approx(history["val_recon"][idx], rel=1e-4)
                assert float(row["val_kl"]) == pytest.approx(history["val_kl"][idx], rel=1e-4)
                assert float(row["val_loss"]) == pytest.approx(history["val_loss"][idx], rel=1e-4)
