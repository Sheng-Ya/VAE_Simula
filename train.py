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
import os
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
    density_weighted_chamfer_distance,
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
            cache_workers=config.cache_workers,
            merge_rvfw=config.merge_rvfw,
        )
        # Substructure labels the loss iterates over (order matches the decoder's
        # per-substructure outputs / m_per_sub): 4 for the atlas, 3 for RVFW-merged.
        self._labels = [float(l) for l in config.substructure_labels]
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

        # Model, optimiser, LR scheduler. m_per_sub (if set) gives per-substructure
        # point budgets (decoder returns lists); normalize_coords enables unit-scale
        # normalization inside the model. See memory reconstruction-diagnosis #2/#3.
        m_arg = tuple(config.m_per_sub) if config.m_per_sub is not None else config.m
        self.model = PointVAE(
            n_points=n_points,
            latent_dim=config.latent_dim,
            m=m_arg,
            normalize=config.normalize_coords,
        ).to(self.device)

        # Optionally warm-start from an existing checkpoint (fine-tuning, or
        # switching the reconstruction loss). Loads model weights only; the
        # optimiser and LR schedule start fresh (usually what you want when the
        # loss changes). Architecture must match (latent_dim, m).
        if config.resume_from is not None:
            ckpt = torch.load(config.resume_from, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            print(f"Resumed model weights from {config.resume_from}")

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
        elif config.recon_loss == "density_weighted_chamfer":
            self._recon_fn = lambda p, t: density_weighted_chamfer_distance(
                p, t, radius=config.dwc_radius, power=config.dwc_power
            )
        elif config.recon_loss == "emd":
            self._recon_fn = lambda p, t: emd_loss(
                p, t, eps=config.emd_eps, n_iters=config.emd_n_iters
            )
        else:
            raise ValueError(
                f"Invalid recon_loss: {config.recon_loss}. Must be one of "
                f"'chamfer', 'density_aware_chamfer', "
                f"'density_weighted_chamfer', or 'emd'."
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

        # The decoder returns tensors (B, S, P, 3) for a uniform m, or per-
        # substructure lists for a per-substructure budget. Normalise to lists.
        # S is the substructure count (4 for the atlas, 3 for RVFW-merged).
        if torch.is_tensor(dense):
            coarse = [coarse[:, i, :, :] for i in range(coarse.shape[1])]
            dense = [dense[:, i, :, :] for i in range(dense.shape[1])]

        targets = []
        for label in self._labels:
            batch_pts = [es[b, :3, es[b, 3, :] == label].T for b in range(es.shape[0])]
            targets.append(torch.stack(batch_pts, dim=0))

        recon = torch.tensor(0.0, device=self.device)
        for i in range(len(self._labels)):
            recon += self._recon_fn(coarse[i], targets[i])
            recon += alpha * self._recon_fn(dense[i], targets[i])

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
    # Architecture + data settings shared by every experiment.
    base = dict(
        device="cuda",
        latent_dim=32,
        m=128,  # dense = m*16 = 2048 pts/substructure (GT counts 78-2358).
        dataset_length=4096,
        cache=True,  # precompute dataset in RAM once -> epochs near-instant.
        cache_workers=32,  # parallelise the one-time cache build (remote box has up to 64 cores).
        batch_size=64,  # use 16 on the 8GB laptop.
        beta_max=0.01,  # KL ~negligible vs the mm^2 recon (acts ~like an AE).
        cycle_steps=25,
    )

    # Pick the experiment here, or override per-process with the VAE_EXPERIMENT
    # env var (e.g. `VAE_EXPERIMENT=chamfer CUDA_VISIBLE_DEVICES=0 uv run python train.py`).
    # History + rationale: memory ``reconstruction-diagnosis``.
    EXPERIMENT = os.environ.get("VAE_EXPERIMENT", "chamfer_crisp")
    experiments = {
        # CRISPNESS run — ALL levers at once (#1 long training + #2 per-substructure
        # point budgets + #3 coordinate normalization):
        #   #1 Beetz ran ~300k steps ≈50× ours & our Chamfer loss was still
        #      descending at epoch 100 → dataset_length=16384 × 400 epochs ≈ 92k
        #      steps (~14×), on a bigger cache to guard against overfitting.
        #   #2 m_per_sub≈GT/16 (LV1500,RV1724,RVFW78,EPI2358) — stops RVFW's 26×
        #      over-generation / off-surface spray (decoder returns per-sub lists).
        #   #3 normalize_coords — unit-scale in, mm out; conditions FoldingNet.
        # From scratch (arch + output scale differ, so no resume). Evaluate with
        # scripts/smoke_crisp.py (handles the per-substructure list outputs).
        "chamfer_crisp": dict(
            recon_loss="chamfer", m_per_sub=(94, 108, 8, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=400, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=150, early_stopping_patience=60,
            run_tag="chamfer_crisp",
        ),
        # chamfer_crisp_3label — the crisp recipe on the 3-LABEL scheme that
        # matches the MVD disease cohort (biv-me VTK folds the RV free wall into
        # the RV label). The dataset merges RVFW(3)->RV(2), EPI(4)->3, giving
        # {1=LV, 2=RV+free wall, 3=EPI}. Budgets ≈ GT/16: LV 1500->94,
        # RV+FW (1724+78=1802)->113, EPI 2358->147. Plain Chamfer + coordinate
        # normalization, from scratch. This SUPERSEDES the 4-label chamfer_crisp /
        # rvfw5 as the pipeline-relevant healthy model (a 4-label model can't be
        # applied to 3-label MVD data). beta_max=0.01 (recon-optimal / ~AE latent,
        # for reconstruction-error OOD). See memory mvd-data-ingestion.
        "chamfer_crisp_3label": dict(
            recon_loss="chamfer",
            merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
            m_per_sub=(94, 113, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=300, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=120, early_stopping_patience=40,
            beta_max=0.01,
            run_tag="chamfer_crisp_3label",
        ),
        # Same as chamfer_crisp_3label but beta_max=0.1 — a MORE regularized latent
        # for the latent-space OOD metric. At beta=0.01 the KL is ~off so the model
        # is essentially a plain autoencoder with an unconstrained latent (fine for
        # reconstruction-error OOD, unusable for latent-distance OOD); Beetz used
        # 0.2 for a disentangled latent. Expect slightly worse reconstruction, a
        # usable latent. Train both and compare recon vs latent quality.
        "chamfer_crisp_3label_b1": dict(
            recon_loss="chamfer",
            merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
            m_per_sub=(94, 113, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=300, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=120, early_stopping_patience=40,
            beta_max=0.1,
            run_tag="chamfer_crisp_3label_b1",
        ),
        # Latent-dimension SWEEP on the beta=0.1 (latent-OOD) recipe, to locate the
        # active-units elbow. At z=32 ALL 32 dims are active (memory latent_activity:
        # participation ratio ~25, no collapse) -> the model is capacity-limited, so
        # we can only find the elbow by probing from ABOVE. Each entry is identical to
        # chamfer_crisp_3label_b1 except latent_dim (+ a self-labelling run_tag), so
        # the checkpoint folders are unambiguous. From scratch (encoder mu/logvar and
        # decoder head widths differ -> no resume). Run at beta=0.1, NOT 0.01 (the
        # near-AE gives a fuzzy elbow). Evaluate each with scripts/latent_activity.py
        # (active count / effective dim) + scripts/analyze_crisp_run.py (recon); the
        # decisive test is OOD separation (scripts/ood_score.py), not healthy recon.
        "chamfer_crisp_3label_b1_z48": dict(
            recon_loss="chamfer",
            merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
            m_per_sub=(94, 113, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=300, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=120, early_stopping_patience=40,
            beta_max=0.1, latent_dim=48,
            run_tag="chamfer_crisp_3label_b1_z48",
        ),
        "chamfer_crisp_3label_b1_z64": dict(
            recon_loss="chamfer",
            merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
            m_per_sub=(94, 113, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=300, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=120, early_stopping_patience=40,
            beta_max=0.1, latent_dim=64,
            run_tag="chamfer_crisp_3label_b1_z64",
        ),
        # chamfer_crisp_rvfw5 — ISOLATE the RVFW-budget change. `dwc_crisp`
        # bundled two edits vs chamfer_crisp (density-weighted Chamfer AND RVFW
        # budget 8->5) and REGRESSED (2.22 vs 2.12mm coverage), with the DWC term
        # over-expanding the RV (spread 106%). This run keeps chamfer_crisp's plain
        # Chamfer loss and changes ONLY the RVFW budget 8->5 (dense 128->80 ≈ GT 78)
        # so we can attribute the RVFW-budget effect on its own:
        #   * vs chamfer_crisp -> pure RVFW-budget ablation (epochs 400->300 is
        #     immaterial; chamfer_crisp's loss flatlined by ~epoch 220).
        #   * vs dwc_crisp    -> pure loss ablation (Chamfer vs density-weighted).
        # From scratch (RVFW head size differs -> no resume). Same 300-epoch
        # schedule as dwc_crisp. Evaluate with scripts/analyze_crisp_run.py; adopt
        # only if it beats chamfer_crisp's 2.12/2.23mm (esp. RVFW 2.43/2.71).
        "chamfer_crisp_rvfw5": dict(
            recon_loss="chamfer", m_per_sub=(94, 108, 5, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=300, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=120, early_stopping_patience=40,
            run_tag="chamfer_crisp_rvfw5",
        ),
        # dwc_crisp — the crisp config (per-substructure budgets + coordinate
        # normalization + long training) but with density-WEIGHTED Chamfer instead
        # of plain Chamfer, targeting the sparse RVFW / RV-outflow tube that hold
        # `chamfer_crisp` back (its two worst substructures). Two changes vs
        # chamfer_crisp, both loss/config-only (NO decoder rewrite):
        #   * recon_loss=density_weighted_chamfer (up-weights sparse GT points by
        #     inverse local density; a reliable mild Pareto win as a fine-tune —
        #     2.62->2.59mm — but never yet combined with the budgets+normalization).
        #   * RVFW budget 8->5 (dense 128->80 ≈ GT 78): removes the residual ~1.6x
        #     over-generation on the thinnest sheet. NB 5 coarse patches is few for
        #     FoldingNet — if RVFW coverage regresses, bump back toward 6-8.
        # From scratch (RVFW head size differs from chamfer_crisp -> no resume).
        # Loss stays mm-scale (normalize rescales output to mm) so beta/alpha and
        # dwc_radius (mm) are unchanged. Evaluate with scripts/analyze_crisp_run.py.
        "dwc_crisp": dict(
            recon_loss="density_weighted_chamfer", dwc_radius=5.0, dwc_power=1.0,
            m_per_sub=(94, 108, 5, 147), normalize_coords=True,
            lr_encoder=1e-3, lr_decoder=1e-3,  # batch_size inherits base (64)
            n_epochs=300, alpha_start=0.0, alpha_warmup=20,
            dataset_length=16384, min_epochs=120, early_stopping_patience=40,
            run_tag="dwc_crisp",
        ),
        # Exp #3 — plain Chamfer from scratch. Current best (~2.6mm, un-deflated):
        # its gradient GROWS with distance, which pulled the deflated RV out.
        "chamfer": dict(
            recon_loss="chamfer",
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=100, alpha_start=0.0, alpha_warmup=20,
            run_tag="chamfer",
        ),
        # Density-weighted Chamfer fine-tune FROM the Chamfer best. Re-weights the
        # coverage term by inverse GT density so the sparse RV outflow tract (RVOT) and
        # thin RVFW get their share of the point budget — attacking the density
        # bias WITHOUT EMD's global blur (EMD fine-tune regressed coverage
        # 2.6->3.9mm; see memory reconstruction-diagnosis). Low LR / short: refine
        # the Chamfer solution, don't overwrite it. Same mm-scale as Chamfer, so
        # beta_max/alpha unchanged.
        "dwc_finetune": dict(
            recon_loss="density_weighted_chamfer", dwc_radius=5.0, dwc_power=1.0,
            resume_from="checkpoints/2026-07-21_1219_cached/best.pt",  # <- Chamfer best.pt
            lr_encoder=1e-4, lr_decoder=1e-4,
            n_epochs=40, alpha_start=1.0, alpha_warmup=1,  # already trained: full dense weight
            min_epochs=12, early_stopping_patience=10,
            run_tag="dwc_finetune",
        ),
        # EMD fine-tune FROM the Chamfer checkpoint. EMD's near-bijective matching
        # forces coverage of sparse regions (RVOT, RVFW). eps=40 — NOT the
        # 0.05 default, which doesn't converge at mm scale (scripts/check_emd_eps).
        # Low LR + few epochs to refine, not overwrite, the Chamfer solution;
        # batch cut for EMD's O(P*Q) cost.
        "emd_finetune": dict(
            recon_loss="emd", emd_eps=40.0, emd_n_iters=100,
            resume_from="checkpoints/2026-07-21_1219_cached/best.pt",  # <- your Chamfer best.pt
            lr_encoder=1e-4, lr_decoder=1e-4,
            n_epochs=25, alpha_start=1.0, alpha_warmup=1,  # already trained: full dense weight
            batch_size=32,
            min_epochs=8, early_stopping_patience=8,
            run_tag="emd_finetune",
        ),
        # DCD (density-AWARE Chamfer) — the old default (Exp 0-2; gave the deflated
        # heart). Kept for reference; known worse than Chamfer.
        "dcd": dict(
            recon_loss="density_aware_chamfer", dcd_alpha=0.004,
            lr_encoder=1e-3, lr_decoder=1e-3,
            n_epochs=100, alpha_start=0.0, alpha_warmup=20,
            run_tag="dcd",
        ),
    }

    config = TrainConfig(**{**base, **experiments[EXPERIMENT]})
    print(f"Experiment: {EXPERIMENT}  (recon_loss={config.recon_loss})")
    trainer = Trainer(config)
    print("Starting training...")
    history = trainer.train()
    print("Training complete.")

    save_path = trainer.checkpoint_dir / "loss_curves.png"
    plot_losses(history, save_path=save_path)


if __name__ == "__main__":
    main()
