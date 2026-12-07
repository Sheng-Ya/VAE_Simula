"""Training configuration dataclass for PointVAE.

Centralises all hyper-parameters and I/O paths for a training run so
they can be imported by both ``train.py`` and any downstream tooling.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Tuple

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
        m: Number of coarse decoder patches per substructure (uniform). The dense
            output has ``m * 16`` points per substructure. Ignored when
            ``m_per_sub`` is set.
        m_per_sub: Optional per-substructure coarse patch budget — set this to
            stop over-generating points on sparse/thin structures (crispness
            lever #2). ``m_i * 16`` should roughly match each substructure's GT
            point count. Length 4 for the atlas scheme ``(LV, RV, RVFW, EPI)``
            (LV~1500, RV~1724, RVFW~78, EPI~2358); length 3 for the RVFW-merged
            MVD scheme ``(LV, RV+FW, EPI)`` (~1500, ~1802, ~2358 -> 94, 113, 147).
            When set, the decoder/loss operate on per-substructure lists. Must be
            the same length as ``substructure_labels``. Defaults to None (uniform).
        merge_rvfw: If True, the dataset folds the RV free wall into the RV label
            (RVFW 3 -> RV 2, EPI 4 -> 3) to match the 3-label MVD disease cohort.
            Pair with ``substructure_labels=(1.0, 2.0, 3.0)`` and a length-3
            ``m_per_sub``. See memory mvd-data-ingestion. Defaults to False.
        substructure_labels: The label values the loss iterates over, in the same
            order as the decoder's per-substructure outputs / ``m_per_sub``.
            ``(1.0, 2.0, 3.0, 4.0)`` for the 4-label atlas; ``(1.0, 2.0, 3.0)``
            for the RVFW-merged 3-label scheme. Defaults to the 4-label atlas.
        normalize_coords: If True, per-sample centre + unit-RMS-radius
            normalization of the input before the encoder, with decoder output
            rescaled back to mm (crispness lever #3). Defaults to False.
        latent_dim: Latent space dimensionality.
        n_sub_points: Points sampled per substructure for the loss target.
            Must be ≤ 78 (RVFW size in UK Biobank atlas).
        alpha_start: Initial α value for the linear reconstruction schedule.
        alpha_end: Final α value for the linear reconstruction schedule.
        alpha_warmup: Steps over which α ramps from ``alpha_start`` to ``alpha_end``.
        cycle_steps: Epochs per β (KL weight) cycle (``beta_schedule="cyclical"``).
        beta_max: Peak β value.
        beta_schedule: ``"cyclical"`` (Fu et al. 2019; ramp + hold, repeating) or
            ``"linear"`` (0 → ``beta_max`` over ``beta_warmup`` epochs, then
            constant). With ``"linear"``, ``best.pt``, early stopping and the LR
            scheduler only start once both warm-ups are over.
        beta_warmup: Epochs of the linear β ramp (``beta_schedule="linear"``).
        dcd_alpha: Temperature for density-aware Chamfer distance, i.e. the
            ``a`` in ``exp(-a * dist^2)``. Coordinates are in mm (heart span
            ~100 mm), so this must be small: at the previous 0.10 the distance
            term saturated to ~0 beyond ~7 mm, giving zero gradient on the
            large (~15 mm) RV error and stalling the fit. 0.004 keeps the term
            active out to ~30 mm. See memory ``reconstruction-diagnosis``.
        recon_loss: Reconstruction loss function. One of ``"chamfer"``,
            ``"density_aware_chamfer"``, ``"density_weighted_chamfer"``, or
            ``"emd"``. Defaults to ``"density_aware_chamfer"``.
        chamfer_sample: If set (only with ``recon_loss="chamfer"``), each
            *training* Chamfer direction averages over this many randomly drawn
            points while searching the full opposite cloud: an unbiased, noisier,
            cheaper loss. Validation always uses the exact loss, so ``val_recon``
            stays comparable across runs. ``None`` (default) = exact everywhere.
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
        cache_workers: Processes for the one-time cache precompute (only used
            when ``cache=True``). 0/1 = serial; higher parallelises the CPU-bound
            build across cores (bit-identical). Useful on many-core machines.
        seed: Random seed for the dataset and torch RNG.
        device: PyTorch device string (e.g. ``"cpu"``, ``"cuda"``).
        log_every: Print metrics every this many epochs.
        log_losses: Whether to stream loss metrics to a TSV file in the
            checkpoint directory.
        min_epochs: Minimum epochs to train before early stopping may trigger.
        early_stopping_patience: Stop if ``val_recon`` has not improved for this
            many epochs (only counted once ``alpha`` has reached ``alpha_end``).
        select_window: ``best.pt`` and early stopping compare the mean
            ``val_recon`` of the last this many monitored epochs, not one
            epoch's value. 1 = no smoothing.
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
    m_per_sub: Tuple[int, ...] | None = None
    merge_rvfw: bool = False
    substructure_labels: Tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    normalize_coords: bool = False
    latent_dim: int = 16
    n_sub_points: int = 64
    alpha_start: float = 0.0
    alpha_end: float = 1.0
    alpha_warmup: int = 40
    cycle_steps: int = 25
    beta_max: float = 0.2
    beta_schedule: str = "cyclical"
    beta_warmup: int = 15
    dcd_alpha: float = 0.004
    recon_loss: str = "density_aware_chamfer"
    chamfer_sample: int | None = None
    dwc_radius: float = 5.0
    dwc_power: float = 1.0
    emd_eps: float = 0.05
    emd_n_iters: int = 100
    dataset_length: int = 4000
    cache: bool = False
    cache_workers: int = 0
    seed: int = 0
    device: str = "cpu"
    log_every: int = 10
    log_losses: bool = True
    min_epochs: int = 20
    early_stopping_patience: int = 15
    select_window: int = 1

    def __post_init__(self) -> None:
        if self.select_window < 1:
            raise ValueError(f"select_window must be >= 1, got {self.select_window}")
        if self.beta_schedule not in ("cyclical", "linear"):
            raise ValueError(
                f"beta_schedule must be 'cyclical' or 'linear', got {self.beta_schedule!r}"
            )
        # 4 labels for the atlas (LV, RV, RVFW, EPI); 3 once RVFW is merged into RV.
        n_labels = 3 if self.merge_rvfw else 4
        if len(self.substructure_labels) != n_labels:
            raise ValueError(
                f"merge_rvfw={self.merge_rvfw} needs {n_labels} substructure_labels, "
                f"got {self.substructure_labels}"
            )
        if self.m_per_sub is not None and len(self.m_per_sub) != n_labels:
            raise ValueError(
                f"m_per_sub needs one budget per substructure ({n_labels}), "
                f"got {self.m_per_sub}"
            )
