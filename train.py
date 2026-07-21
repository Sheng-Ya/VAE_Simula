"""Training script for the PointVAE on UK Biobank cardiac point cloud data.

Orchestrates data loading, forward/backward passes, optimiser stepping,
metric logging, and model checkpointing.

Usage (standalone)::

    python train.py

Importable API::

    from train import Trainer
    from utils.helpers import plot_losses
    from configs.train_config import TrainConfig
    cfg = TrainConfig(data_dir="data/", n_epochs=100)
    trainer = Trainer(cfg)
    trainer.train()


"""

from __future__ import annotations

import dataclasses
from datetime import datetime
from pathlib import Path
from typing import List, TypedDict

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.train_config import TrainConfig
from datasets.point_cloud_dataset import PointCloudDataset
from models import (
    CyclicalSchedule,
    LinearSchedule,
    PointVAE,
)
from models.loss import (
    chamfer_distance,
    density_aware_chamfer_distance,
    emd_loss,
    kl_divergence,
)
from utils.helpers import plot_losses, split_by_substructure
from utils.structures import TrainingHistory

# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Manages the full training lifecycle for PointVAE.

    Args:
        config: A :class:`TrainConfig` instance.
    """

    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        torch.manual_seed(config.seed)

        if config.device == "mps":
            if not torch.backends.mps.is_available():
                self.device = torch.device("cpu")
                print(
                    "Warning: MPS device requested but not available. Falling back to CPU."
                )
            else:
                self.device = torch.device("mps")
        else:
            self.device = torch.device(config.device)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        if config.run_tag:
            stamp = f"{stamp}_{config.run_tag}"
        self.checkpoint_dir = Path(config.checkpoint_dir) / stamp
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Dataset and loaders
        if config.cache:
            print(
                f"Precomputing {config.dataset_length}-sample dataset cache "
                "(one-time, ~100s)...",
                flush=True,
            )
        dataset = PointCloudDataset(
            data_dir=config.data_dir,
            length=config.dataset_length,
            seed=config.seed,
            cache=config.cache,
        )
        n_val = max(1, len(dataset) // 10)
        n_train = len(dataset) - n_val
        train_ds, val_ds = torch.utils.data.random_split(
            dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(config.seed),
        )
        # With caching, __getitem__ is a trivial in-memory lookup, so worker
        # processes (and their fork/IPC/thread-oversubscription overhead) are
        # unnecessary — run in the main process.
        n_workers = 0 if config.cache else 10
        loader_kwargs: dict = {"num_workers": n_workers}
        if n_workers > 0:
            loader_kwargs["persistent_workers"] = True
        self.train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            **loader_kwargs,
        )
        self.val_loader = DataLoader(
            val_ds,
            batch_size=config.batch_size,
            shuffle=False,
            **loader_kwargs,
        )

        # Infer n_points from first sample
        n_points = dataset[0][0].shape[-1]

        # Model, optimiser, LR scheduler
        self.model = PointVAE(
            n_points=n_points,
            latent_dim=config.latent_dim,
            m=config.m,
        ).to(self.device)
        enc_lr = config.lr_encoder if config.lr_encoder is not None else config.lr
        dec_lr = config.lr_decoder if config.lr_decoder is not None else config.lr
        self.optimizer = optim.AdamW(
            [
                {"params": self.model.encoder.parameters(), "lr": enc_lr},
                {"params": self.model.decoder.parameters(), "lr": dec_lr},
            ]
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=config.lr_factor,
            patience=config.lr_patience,
        )

        # Annealing schedules
        self._alpha_sched = LinearSchedule(
            alpha_start=config.alpha_start,
            alpha_end=config.alpha_end,
            warmup_steps=config.alpha_warmup,
        )
        self._beta_sched = CyclicalSchedule(
            beta_max=config.beta_max,
            cycle_steps=config.cycle_steps,
        )

        # Select reconstruction function based on config
        if config.recon_loss == "chamfer":
            self._recon_fn = chamfer_distance
        elif config.recon_loss == "density_aware_chamfer":
            self._recon_fn = lambda p, t: density_aware_chamfer_distance(
                p, t, alpha=config.dcd_alpha
            )
        elif config.recon_loss == "emd":
            self._recon_fn = lambda p, t: emd_loss(
                p, t, eps=config.emd_eps, n_iters=config.emd_n_iters
            )
        else:
            raise ValueError(
                f"Invalid recon_loss: {config.recon_loss}. Must be one of "
                f"'chamfer', 'density_aware_chamfer', or 'emd'."
            )

        self._best_val_loss: float = float("inf")
        self._best_recon: float = float("inf")
        self._best_epoch: int = -1
        self._epochs_no_improve: int = 0

    def train(self) -> TrainingHistory:
        """Run the full training loop for ``config.n_epochs`` epochs.

        Returns:
            :class:`TrainingHistory` with per-epoch loss components.
        """
        history: TrainingHistory = {
            "train_epochs": [],
            "train_recon": [],
            "train_kl": [],
            "train_loss": [],
            "val_epochs": [],
            "val_recon": [],
            "val_kl": [],
            "val_loss": [],
        }

        # disable=None auto-hides the bar when output is not a terminal (e.g.
        # captured to an HPC log file), but keeps it for interactive runs.
        pbar = tqdm(range(self.config.n_epochs), desc="Training", disable=None)

        for epoch in pbar:
            alpha = self._alpha_sched.get(epoch)
            beta = self._beta_sched.get(epoch)
            train_recon, train_kl, train_loss = self.train_epoch(epoch)
            val_recon, val_kl, val_loss = self.val_epoch(epoch)

            history["train_epochs"].append(epoch + 1)
            history["train_recon"].append(train_recon)
            history["train_kl"].append(train_kl)
            history["train_loss"].append(train_loss)
            history["val_epochs"].append(epoch + 1)
            history["val_recon"].append(val_recon)
            history["val_kl"].append(val_kl)
            history["val_loss"].append(val_loss)

            if self.config.log_losses:
                self._log_epoch_tsv(
                    epoch + 1,
                    alpha,
                    beta,
                    train_recon,
                    train_kl,
                    train_loss,
                    val_recon,
                    val_kl,
                    val_loss,
                )

            # Select "best" by val_recon, and only once alpha has plateaued at
            # alpha_end. During warmup a low alpha makes recon artificially
            # small, so tracking it earlier would always pick an early,
            # untrained epoch. This same signal drives early stopping.
            monitoring = epoch >= self.config.alpha_warmup
            is_best = monitoring and val_recon < self._best_recon
            if is_best:
                self._best_recon = val_recon
                self._best_epoch = epoch
                self._epochs_no_improve = 0
            elif monitoring:
                self._epochs_no_improve += 1

            save_epoch_file = (epoch + 1) % self.config.log_every == 0

            if is_best or save_epoch_file:
                self.save_checkpoint(epoch, val_loss, save_epoch_file, is_best=is_best)

            pbar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

            self.scheduler.step(val_loss)

            # Early stopping: once past min_epochs, stop if val_recon has not
            # improved for `early_stopping_patience` monitored epochs.
            if (
                epoch + 1 >= self.config.min_epochs
                and self._epochs_no_improve >= self.config.early_stopping_patience
            ):
                print(
                    f"\nEarly stopping at epoch {epoch + 1}: no val_recon "
                    f"improvement for {self._epochs_no_improve} epochs "
                    f"(best epoch {self._best_epoch + 1}, val_recon "
                    f"{self._best_recon:.4f})."
                )
                break

        best_idx = (
            self._best_epoch
            if self._best_epoch >= 0
            else len(history["val_loss"]) - 1
        )
        print(
            f"\nBest epoch: {best_idx + 1} | "
            f"val_recon={history['val_recon'][best_idx]:.4f} | "
            f"val_loss={history['val_loss'][best_idx]:.4f}"
        )

        return history

    def _compute_loss(
        self, ed: torch.Tensor, es: torch.Tensor, alpha: float, beta: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass and objective computation for a single batch.

        Returns ``(recon, kl, loss)`` as unscaled tensors.
        """
        coarse, dense, mu, logvar = self.model(ed)

        targets = []
        for label in [1.0, 2.0, 3.0, 4.0]:
            batch_pts = [es[b, :3, es[b, 3, :] == label].T for b in range(es.shape[0])]
            targets.append(torch.stack(batch_pts, dim=0))

        recon = torch.tensor(0.0, device=self.device)
        for i in range(4):
            recon += self._recon_fn(coarse[:, i, :, :], targets[i])
            recon += alpha * self._recon_fn(dense[:, i, :, :], targets[i])

        kl = kl_divergence(mu, logvar)
        loss = recon + beta * kl
        return recon, kl, loss

    def train_epoch(self, epoch: int) -> tuple[float, float, float]:
        """Run one training epoch and return (recon, kl, total) losses."""
        self.model.train()
        total_recon = 0.0
        total_kl = 0.0
        total_loss = 0.0
        n_batches = 0

        alpha = self._alpha_sched.get(epoch)
        beta = self._beta_sched.get(epoch)

        for ed, es in self.train_loader:
            ed = ed.to(self.device)
            es = es.to(self.device)

            recon, kl, loss = self._compute_loss(ed, es, alpha, beta)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_recon += recon.item()
            total_kl += kl.item()
            total_loss += loss.item()
            n_batches += 1

        avg_recon = total_recon / max(n_batches, 1)
        avg_kl = total_kl / max(n_batches, 1)
        avg_loss = total_loss / max(n_batches, 1)
        return avg_recon, avg_kl, avg_loss

    def val_epoch(self, epoch: int) -> tuple[float, float, float]:
        """Run one validation epoch and return (recon, kl, total) losses."""
        self.model.eval()
        total_recon = 0.0
        total_kl = 0.0
        total_loss = 0.0
        n_batches = 0

        alpha = self._alpha_sched.get(epoch)
        beta = self._beta_sched.get(epoch)

        with torch.no_grad():
            for ed, es in self.val_loader:
                ed = ed.to(self.device)
                es = es.to(self.device)

                recon, kl, loss = self._compute_loss(ed, es, alpha, beta)

                total_recon += recon.item()
                total_kl += kl.item()
                total_loss += loss.item()
                n_batches += 1

        avg_recon = total_recon / max(n_batches, 1)
        avg_kl = total_kl / max(n_batches, 1)
        avg_loss = total_loss / max(n_batches, 1)
        return avg_recon, avg_kl, avg_loss

    def save_checkpoint(
        self,
        epoch: int,
        val_loss: float,
        save_epoch_file=True,
        is_best: bool = False,
    ) -> None:
        """Save a checkpoint dynamically.

        Saves an epoch-specific checkpoint file only if save_epoch_file is True.
        Saves directly to best.pt if is_best is True.
        """
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "config": dataclasses.asdict(self.config),
        }

        # 1. Save regular log interval checkpoint if requested
        if save_epoch_file:
            ckpt_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(state, ckpt_path)

        # 2. Save directly to best.pt if it's the top-performing epoch
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(state, best_path)

    def _log_epoch_tsv(
        self,
        epoch: int,
        alpha: float,
        beta: float,
        train_recon: float,
        train_kl: float,
        train_loss: float,
        val_recon: float,
        val_kl: float,
        val_loss: float,
    ) -> None:
        """Append one row of per-epoch loss metrics to ``losses.tsv``.

        Writes the header on the first call, then appends one row per epoch.
        The file is opened and closed on each write so that data is preserved
        even if the training process is interrupted.
        """
        tsv_path = self.checkpoint_dir / "losses.tsv"
        write_header = not tsv_path.exists()
        with open(tsv_path, "a") as f:
            if write_header:
                f.write(
                    "\t".join(
                        [
                            "epoch",
                            "alpha",
                            "beta",
                            "train_recon",
                            "train_kl",
                            "train_loss",
                            "val_recon",
                            "val_kl",
                            "val_loss",
                        ]
                    )
                    + "\n"
                )
            f.write(
                "\t".join(
                    [
                        str(epoch),
                        f"{alpha:.3f}",
                        str(beta),
                        f"{train_recon:.4f}",
                        f"{train_kl:.4f}",
                        f"{train_loss:.4f}",
                        f"{val_recon:.4f}",
                        f"{val_kl:.4f}",
                        f"{val_loss:.4f}",
                    ]
                )
                + "\n"
            )


def main() -> None:
    """Run training using training configuration file."""
    # Experiment #2: fix the diffuse / under-fit reconstruction. The prior run
    # showed the fit is limited by the LOSS and the DECODER, not latent
    # capacity (widening z 16->32 did not help), so this run fixes those.
    # Full diagnosis: memory ``reconstruction-diagnosis``.
    config = TrainConfig(
        device="cuda",
        batch_size=64,  # HPC L40S (48GB): ~63% VRAM, big speedup. Use 16 on the 8GB laptop.
        n_epochs=100,
        # Encoder LR was 10x below the decoder (1e-4) -> under-trained encoder,
        # weak latent code. Match the decoder so the latent is informative.
        lr_encoder=1e-3,
        lr_decoder=1e-3,
        latent_dim=32,
        m=128,  # was 256: dense output 4096->2048 pts/substructure. GT counts are
        # 78-2358, so 4096 grossly over-generated (blur + high metric floor).
        dataset_length=4096,
        cache=True,  # precompute dataset in RAM once (~100s) -> epochs near-instant
                     # (~2h run -> ~15min). Identical results; deterministic gen.
        run_tag="cached",  # labels the output folder (…_cached) so this run is easy
                           # to A/B against the uncached Exp #3 run. Clear it later.
        alpha_warmup=20,
        alpha_start=0.0,
        dcd_alpha=0.004,  # (unused with recon_loss="chamfer"; kept for reference)
        beta_max=0.01,
        cycle_steps=25,
        # Exp #3: DCD — even at a=0.004 — is distance-INSENSITIVE over the working
        # range, so it tolerated a deflated reconstruction (RV cavity at ~65% of
        # true radius; endo/epi pulled inward). Plain Chamfer's gradient GROWS
        # with distance -> forces the surface out to full extent. Smoke-validated:
        # RV spread 60%->~90%, RV coverage 9->~4.5mm. See [[reconstruction-diagnosis]].
        # NOTE: chamfer recon is large (mm^2) so beta*KL is now ~negligible (acts
        # like an AE) — fine for fidelity; retune beta_max before the OOD latent work.
        recon_loss="chamfer",
        min_epochs=20,
        early_stopping_patience=15,
    )
    trainer = Trainer(config)
    print("Starting training...")
    history = trainer.train()
    print("Training complete.")

    save_path = trainer.checkpoint_dir / "loss_curves.png"
    plot_losses(history, save_path=save_path)


if __name__ == "__main__":
    main()
