"""Training configuration dataclass for PointVAE.

Centralises all hyper-parameters and I/O paths for a training run so
they can be imported by both ``train.py`` and any downstream tooling.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

# ---------------------------------------------------------------------------
# Defaults (resolved relative to project root)
# ---------------------------------------------------------------------------

_PROJECT_ROOT: Path = Path(__file__).parent.parent
_DEFAULT_DATA_DIR: str = str(_PROJECT_ROOT / "data")
_DEFAULT_CHECKPOINT_DIR: str = str(_PROJECT_ROOT / "checkpoints")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TrainConfig:
    """Hyper-parameters and I/O paths for a PointVAE training run.

    Args:
        data_dir: Path to the directory containing the atlas HDF5 file.
        checkpoint_dir: Directory where checkpoints are saved.
        run_tag: Optional label appended to the timestamped checkpoint folder
            name (e.g. ``2026-07-21_1530_cached``), to distinguish runs.
        resume_from: Optional path to a checkpoint ``.pt`` whose model weights
            are loaded before training starts (fine-tuning / switching loss).
            Only the model weights are loaded, not optimiser/epoch. Defaults to
            None (train from random init).
        n_epochs: Number of training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate (used when ``lr_encoder`` and ``lr_decoder``
            are not specified).
        lr_encoder: Encoder learning rate. Falls back to ``lr`` if unset.
        lr_decoder: Decoder learning rate. Falls back to ``lr`` if unset.
        m: Number of coarse decoder patches per substructure.
        latent_dim: Latent space dimensionality.
        n_sub_points: Points sampled per substructure for the loss target.
            Must be ≤ 78 (RVFW size in UK Biobank atlas).
        alpha_start: Initial α value for the linear reconstruction schedule.
        alpha_end: Final α value for the linear reconstruction schedule.
        alpha_warmup: Steps over which α ramps from ``alpha_start`` to ``alpha_end``.
        cycle_steps: Steps per β (KL weight) cycle.
        beta_max: Peak β value.
        dcd_alpha: Temperature for density-aware Chamfer distance, i.e. the
            ``a`` in ``exp(-a * dist^2)``. Coordinates are in mm (heart span
            ~100 mm), so this must be small: at the previous 0.10 the distance
            term saturated to ~0 beyond ~7 mm, giving zero gradient on the
            large (~15 mm) RV error and stalling the fit. 0.004 keeps the term
            active out to ~30 mm. See memory ``reconstruction-diagnosis``.
        recon_loss: Reconstruction loss function. One of ``"chamfer"``,
            ``"density_aware_chamfer"``, ``"density_weighted_chamfer"``, or
            ``"emd"``. Defaults to ``"density_aware_chamfer"``.
        dwc_radius: Neighbourhood radius (mm) for the local GT density estimate
            in density-weighted Chamfer (only used when
            ``recon_loss="density_weighted_chamfer"``).
        dwc_power: Exponent on inverse GT density for density-weighted Chamfer.
            1.0 = full inverse-density weighting, 0.0 = plain Chamfer.
        emd_eps: Entropy regularisation strength for EMD loss
            (only used when ``recon_loss="emd"``).
        emd_n_iters: Number of Sinkhorn iterations for EMD loss
            (only used when ``recon_loss="emd"``).
        dataset_length: Number of samples per epoch.
        cache: If True, precompute the whole dataset in memory once so epochs
            after the first are near-instant (the atlas back-projection is the
            CPU bottleneck). Identical results; see ``PointCloudDataset``.
        seed: Random seed for the dataset and torch RNG.
        device: PyTorch device string (e.g. ``"cpu"``, ``"cuda"``).
        log_every: Print metrics every this many epochs.
        log_losses: Whether to stream loss metrics to a TSV file in the
            checkpoint directory.
        min_epochs: Minimum epochs to train before early stopping may trigger.
        early_stopping_patience: Stop if ``val_recon`` has not improved for this
            many epochs (only counted once ``alpha`` has reached ``alpha_end``).
    """

    data_dir: str = _DEFAULT_DATA_DIR
    checkpoint_dir: str = _DEFAULT_CHECKPOINT_DIR
    run_tag: str = ""
    resume_from: str | None = None
    n_epochs: int = 100
    batch_size: int = 32
    lr: float = 1e-3
    lr_encoder: float | None = None
    lr_decoder: float | None = None
    lr_patience: int = 10
    lr_factor: float = 0.5
    m: int = 256
    latent_dim: int = 16
    n_sub_points: int = 64
    alpha_start: float = 0.0
    alpha_end: float = 1.0
    alpha_warmup: int = 40
    cycle_steps: int = 25
    beta_max: float = 0.2
    dcd_alpha: float = 0.004
    recon_loss: str = "density_aware_chamfer"
    dwc_radius: float = 5.0
    dwc_power: float = 1.0
    emd_eps: float = 0.05
    emd_n_iters: int = 100
    dataset_length: int = 4000
    cache: bool = False
    seed: int = 0
    device: str = "cpu"
    log_every: int = 10
    log_losses: bool = True
    min_epochs: int = 20
    early_stopping_patience: int = 15
