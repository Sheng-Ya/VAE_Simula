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
import importlib.metadata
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
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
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
        if config.beta_schedule == "linear":
            self._beta_sched = LinearSchedule(
                alpha_start=0.0,
                alpha_end=config.beta_max,
                warmup_steps=config.beta_warmup,
            )
            # best.pt, early stopping and LR steps wait for both ramps to finish.
            self._monitor_from = max(config.alpha_warmup, config.beta_warmup)
        else:
            self._beta_sched = CyclicalSchedule(
                beta_max=config.beta_max,
                cycle_steps=config.cycle_steps,
            )
            self._monitor_from = config.alpha_warmup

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
        # Training may use the cheaper subsampled Chamfer; validation stays exact.
        self._train_recon_fn = self._recon_fn
        if config.chamfer_sample is not None:
            if config.recon_loss != "chamfer":
                raise ValueError("chamfer_sample requires recon_loss='chamfer'.")
            self._train_recon_fn = lambda p, t: chamfer_distance(
                p, t, n_sample=config.chamfer_sample
            )

        self._best_recon: float = float("inf")  # smoothed val_recon of best.pt
        self._monitored: list[float] = []  # val_recon since monitoring began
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
            # val_recon jumps by ±2-3 between epochs, so it is averaged over the
            # last `select_window` monitored epochs before comparing.
            monitoring = epoch >= self._monitor_from
            score = float("inf")
            if monitoring:
                self._monitored.append(val_recon)
                window = self._monitored[-self.config.select_window :]
                score = sum(window) / len(window)
            is_best = monitoring and score < self._best_recon
            if is_best:
                self._best_recon = score
                self._best_epoch = epoch
                self._epochs_no_improve = 0
            elif monitoring:
                self._epochs_no_improve += 1

            save_epoch_file = (epoch + 1) % self.config.log_every == 0

            if is_best or save_epoch_file:
                self.save_checkpoint(epoch, val_loss, save_epoch_file, is_best=is_best)

            pbar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

            # Step on val_recon (val_loss carries the β-weighted KL term), and
            # not during warm-up, where α/β ramps move the loss on their own.
            if monitoring:
                self.scheduler.step(val_recon)

            # Early stopping: once past min_epochs, stop if val_recon has not
            # improved for `early_stopping_patience` monitored epochs.
            if (
                epoch + 1 >= self.config.min_epochs
                and self._epochs_no_improve >= self.config.early_stopping_patience
            ):
                print(
                    f"\nEarly stopping at epoch {epoch + 1}: no val_recon "
                    f"improvement for {self._epochs_no_improve} epochs "
                    f"(best epoch {self._best_epoch + 1}, smoothed val_recon "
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
        # Atlas hearts share one node layout, so one index serves the whole
        # batch (one sync instead of B per label); fall back per sample if not.
        same_layout = bool((es[:, 3, :] == es[:1, 3, :]).all())
        for label in self._labels:
            if same_layout:
                idx = (es[0, 3, :] == label).nonzero().squeeze(1)
                targets.append(es[:, :3, idx].transpose(1, 2))
            else:
                batch_pts = [es[b, :3, es[b, 3, :] == label].T for b in range(es.shape[0])]
                targets.append(torch.stack(batch_pts, dim=0))

        recon_fn = self._train_recon_fn if self.model.training else self._recon_fn
        recon = torch.tensor(0.0, device=self.device)
        for i in range(len(self._labels)):
            recon += recon_fn(coarse[i], targets[i])
            recon += alpha * recon_fn(dense[i], targets[i])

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
            # Score scaling differs between ukb-atlas versions (PLAN.md step 1).
            "ukb_atlas_version": importlib.metadata.version("ukb-atlas"),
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
                            "lr",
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
                        # Encoder LR; ReduceLROnPlateau scales both groups alike.
                        f"{self.optimizer.param_groups[0]['lr']:.3g}",
                    ]
                )
                + "\n"
            )


def main() -> None:
    """Run training using training configuration file."""
    # VAE_DEVICE=cuda|mps|cpu overrides; "auto" picks CUDA, then MPS, then CPU.
    device = os.environ.get("VAE_DEVICE", "auto")
    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )

    # Architecture + data settings shared by every experiment.
    base = dict(
        device=device,
        latent_dim=32,
        m=128,  # dense = m*16 = 2048 pts/substructure (GT counts 78-2358).
        dataset_length=4096,
        cache=True,  # precompute dataset in RAM once -> epochs near-instant.
        # Parallelise the one-time cache build over the cores we were given.
        cache_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)),
        batch_size=64,  # use 16 on the 8GB laptop.
        beta_max=0.01,  # KL ~negligible vs the mm^2 recon (acts ~like an AE).
        cycle_steps=25,
    )

    # The default is the production recipe, so a bare `uv run train.py` trains the
    # model the OOD pipeline actually uses. Override per-process with the
    # VAE_EXPERIMENT env var, e.g.
    #   VAE_EXPERIMENT=chamfer_crisp_3label_b1 CUDA_VISIBLE_DEVICES=1 uv run python train.py
    # Superseded experiments (dcd, chamfer, emd/dwc fine-tunes, dwc_crisp,
    # chamfer_crisp_rvfw5) were removed at handover; see git history.
    # History + rationale: memory ``reconstruction-diagnosis``.
    EXPERIMENT = os.environ.get("VAE_EXPERIMENT", "chamfer_crisp_3label")
    # atlas_* experiments take β from VAE_BETA (one run per β in the sweep).
    beta_env = os.environ.get("VAE_BETA")
    if EXPERIMENT.startswith("atlas_") and beta_env is None:
        raise SystemExit(f"{EXPERIMENT} needs VAE_BETA, e.g. VAE_BETA=0.05")
    beta = float(beta_env) if beta_env is not None else None
    # Retraining recipe after the σ fix (docs/PLAN.md, "Retraining setup"):
    # 3 labels, RMS-radius normalisation, linear β warm-up then constant, and run
    # length set by steps: 32,768 samples (≈461 steps/epoch at 90% train).
    atlas = dict(
        recon_loss="chamfer",
        merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
        m_per_sub=(94, 113, 147), normalize_coords=True,
        lr_encoder=1e-3, lr_decoder=1e-3,
        dataset_length=32768,
        alpha_start=0.0, alpha_warmup=10,
        beta_schedule="linear", beta_warmup=15, beta_max=beta,
    )
    experiments = {
        # β sweep, β ∈ {0.01, 0.05, 0.1, 0.2}: about 15k steps, no early stopping,
        # so every β trains equally long. Pick β with scripts/pick_sweep_beta.py
        # (last-5-epoch mean val_recon, +10% rule). Submit with train_sweep_slurm.sh.
        "atlas_sweep": dict(
            **atlas, n_epochs=32, min_epochs=32, run_tag=f"atlas_sweep_b{beta}",
        ),
        # The chosen β, about 60k steps, with early stopping.
        "atlas_final": dict(
            **atlas, n_epochs=128, min_epochs=40, early_stopping_patience=10,
            select_window=5,
            run_tag=f"atlas_final_b{beta}",
        ),
        # CRISPNESS run — ALL levers at once (#1 long training + #2 per-substructure
        # point budgets + #3 coordinate normalization):
        #   #1 Beetz ran ~300k steps ≈50× ours & our Chamfer loss was still
        #      descending at epoch 100 → dataset_length=16384 × 400 epochs ≈ 92k
        #      steps (~14×), on a bigger cache to guard against overfitting.
        #   #2 m_per_sub≈GT/16 (LV1500,RV1724,RVFW78,EPI2358) — stops RVFW's 26×
        #      over-generation / off-surface spray (decoder returns per-sub lists).
        #   #3 normalize_coords — unit-scale in, mm out; conditions FoldingNet.
        # From scratch (arch + output scale differ, so no resume). Evaluate with
        # scripts/analyze_crisp_run.py (handles the per-substructure list outputs).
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
