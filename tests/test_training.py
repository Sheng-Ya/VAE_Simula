"""Integration tests for the training pipeline (train.py).

Covers:
  - Single training step completes without error.
  - Loss is finite after a step.
  - Model parameters change after a gradient update.
  - Checkpoint file is created on disk with the expected structure.
  - Model weights can be restored from a saved checkpoint.
  - Best checkpoint is overwritten when validation loss improves.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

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
    n_epochs=1,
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
    log_every=1,
)


# ---------------------------------------------------------------------------
# Task 1: Setup Training Loop
# ---------------------------------------------------------------------------


class TestTrainingStep:
    """A single forward-backward step must complete cleanly."""

    @pytest.fixture(scope="class")
    def trainer(self, tmp_path_factory):
        """Trainer with tiny model, one epoch, checkpoints in a temp dir."""
        ckpt_dir = tmp_path_factory.mktemp("checkpoints")
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(ckpt_dir))
        return Trainer(cfg)

    def test_step_completes_without_error(self, trainer) -> None:
        """train_epoch() must return a finite mean loss without raising."""
        loss = trainer.train_epoch(epoch=0)
        assert loss is not None

    def test_loss_is_finite(self, trainer) -> None:
        import math
        _, _, loss = trainer.train_epoch(epoch=0)
        assert math.isfinite(loss), f"Loss is not finite: {loss}"

    def test_loss_is_positive(self, trainer) -> None:
        _, _, loss = trainer.train_epoch(epoch=0)
        assert loss > 0.0

    def test_parameters_change_after_step(self) -> None:
        """Model parameters must be updated after a gradient step."""
        import copy
        ckpt_dir = Path("/tmp/test_ckpt_params")
        ckpt_dir.mkdir(exist_ok=True)
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(ckpt_dir))
        trainer = Trainer(cfg)
        params_before = copy.deepcopy(
            list(trainer.model.parameters())
        )
        trainer.train_epoch(epoch=0)
        params_after = list(trainer.model.parameters())
        changed = any(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(params_before, params_after)
        )
        assert changed, "No parameters changed after a training step"


# ---------------------------------------------------------------------------
# Task 2: Checkpointing and Metrics
# ---------------------------------------------------------------------------


class TestCheckpointing:
    """Checkpoint save / load / best-model logic."""

    @pytest.fixture
    def trainer(self, tmp_path):
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(tmp_path))
        return Trainer(cfg)

    def test_checkpoint_file_created(self, trainer) -> None:
        """save_checkpoint() must write a file to the checkpoint directory."""
        trainer.save_checkpoint(epoch=0, val_loss=100.0, is_best=False)
        files = list(trainer.checkpoint_dir.iterdir())
        assert len(files) >= 1

    def test_checkpoint_has_required_keys(self, trainer) -> None:
        """Saved checkpoint must contain model/optimizer state and metadata."""
        trainer.save_checkpoint(epoch=1, val_loss=50.0, is_best=False)
        ckpt_files = sorted(trainer.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        assert ckpt_files, "No epoch checkpoint file found"
        ckpt = torch.load(ckpt_files[-1], weights_only=False)
        for key in ("epoch", "model_state_dict", "optimizer_state_dict", "val_loss"):
            assert key in ckpt, f"Missing key '{key}' in checkpoint"

    def test_model_restored_from_checkpoint(self, trainer) -> None:
        """Loading a checkpoint must restore identical model weights."""
        trainer.save_checkpoint(epoch=2, val_loss=40.0, is_best=False)
        ckpt_files = sorted(trainer.checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        ckpt = torch.load(ckpt_files[-1], weights_only=False)

        # Build a fresh trainer and load weights
        cfg2 = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(trainer.checkpoint_dir.parent))
        trainer2 = Trainer(cfg2)
        trainer2.model.load_state_dict(ckpt["model_state_dict"])

        for (n1, p1), (n2, p2) in zip(
            trainer.model.named_parameters(),
            trainer2.model.named_parameters(),
        ):
            assert torch.equal(p1, p2), f"Parameter '{n1}' differs after restore"

    def test_best_checkpoint_written_when_is_best(self, trainer, tmp_path) -> None:
        """When is_best=True a 'best.pt' file must be created."""
        trainer.save_checkpoint(epoch=3, val_loss=10.0, is_best=True)
        assert (trainer.checkpoint_dir / "best.pt").exists()

    def test_best_checkpoint_not_written_when_not_best(
        self, trainer
    ) -> None:
        """When is_best=False no 'best.pt' must be created (unless pre-existing)."""
        trainer.save_checkpoint(epoch=4, val_loss=999.0, is_best=False)
        assert not (trainer.checkpoint_dir / "best.pt").exists()

    def test_val_epoch_returns_finite_loss(self, trainer) -> None:
        """val_epoch() must return a finite scalar loss."""
        import math
        _, _, loss = trainer.val_epoch(epoch=0)
        assert math.isfinite(loss)


class TestChamferSample:
    """chamfer_sample subsamples the training loss only; validation stays exact."""

    def test_rejects_non_chamfer_loss(self, tmp_path) -> None:
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(tmp_path),
                          recon_loss="emd", chamfer_sample=4)
        with pytest.raises(ValueError, match="chamfer_sample"):
            Trainer(cfg)

    def test_eval_loss_is_exact(self, tmp_path) -> None:
        cfg = TrainConfig(**_FAST_CONFIG, checkpoint_dir=str(tmp_path),
                          recon_loss="chamfer", chamfer_sample=4)
        trainer = Trainer(cfg)
        ed, es = next(iter(trainer.val_loader))
        trainer.model.eval()
        with torch.no_grad():
            r1, _, _ = trainer._compute_loss(ed, es, 1.0, 0.0)
            r2, _, _ = trainer._compute_loss(ed, es, 1.0, 0.0)
            trainer.model.train()
            r_train, _, _ = trainer._compute_loss(ed, es, 1.0, 0.0)
        assert r1 == r2  # a 4-point sample would differ between calls
        assert r_train != r1


class TestLinearBetaSchedule:
    """beta_schedule='linear': ramp to beta_max, hold, and monitor only after both ramps."""

    def test_ramp_hold_and_monitor_start(self, tmp_path) -> None:
        cfg = TrainConfig(**{**_FAST_CONFIG, "alpha_warmup": 3}, checkpoint_dir=str(tmp_path),
                          beta_schedule="linear", beta_warmup=5)
        trainer = Trainer(cfg)
        sched = trainer._beta_sched
        assert sched.get(0) == 0.0
        assert sched.get(5) == pytest.approx(cfg.beta_max)
        assert sched.get(50) == pytest.approx(cfg.beta_max)
        assert trainer._monitor_from == 5


class TestSmoothedBestSelection:
    """best.pt follows the windowed mean of val_recon, not one noisy epoch."""

    # Epoch 1 dips alone (noise); epochs 3-5 are lower on average.
    VAL = [10.0, 5.0, 9.0, 6.0, 6.0, 6.0]

    def _best_epoch(self, tmp_path, window: int) -> int:
        cfg = TrainConfig(
            **{**_FAST_CONFIG, "n_epochs": len(self.VAL), "alpha_warmup": 0,
               "min_epochs": 100, "log_losses": False},
            checkpoint_dir=str(tmp_path), select_window=window,
        )
        trainer = Trainer(cfg)
        vals = iter(self.VAL)
        trainer.train_epoch = lambda epoch: (0.0, 0.0, 0.0)
        trainer.val_epoch = lambda epoch: (next(vals), 0.0, 0.0)
        trainer.save_checkpoint = lambda *a, **k: None
        trainer.train()
        return trainer._best_epoch

    def test_window_1_keeps_the_single_lowest_epoch(self, tmp_path) -> None:
        assert self._best_epoch(tmp_path, window=1) == 1

    def test_window_3_ignores_a_lone_dip(self, tmp_path) -> None:
        # Means: 10, 7.5, 8, 6.67, 7, 6 -> last epoch.
        assert self._best_epoch(tmp_path, window=3) == 5
