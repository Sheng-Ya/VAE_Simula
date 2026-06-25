"""Validation script for the PointVAE model.

Runs a short training loop (default: 500 Adam steps) on synthetic cardiac
point cloud data from the UK Biobank atlas, using a linear α schedule and
a cyclical β (KL weight) schedule.  Produces a 2-panel loss + schedule plot
saved to ``assets/``.

Usage::

    uv run scripts/validate_vae.py

"""

from __future__ import annotations

import itertools
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from utils.helpers import split_by_substructure

# Resolve paths relative to this file so the script works from any cwd.
_REPO_ROOT = Path(__file__).parent.parent
_DATA_DIR = _REPO_ROOT / "data"
_ASSETS_DIR = _REPO_ROOT / "assets"


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------


def run(
    n_steps: int = 500,
    data_dir: str | Path = _DATA_DIR,
    batch_size: int = 4,
    lr: float = 1e-3,
    n_sub_points: int = 64,
    m: int = 256,
    latent_dim: int = 16,
    alpha_end: float = 1.0,
    alpha_warmup: int = 200,
    cycle_steps: int = 100,
    beta_max: float = 0.2,
    seed: int = 0,
    save_figure: bool = True,
    figure_path: str | Path | None = None,
    repeat_batch: bool = False,
) -> dict:
    """Run a short PointVAE training loop and optionally save a figure.

    Args:
        n_steps: Number of optimisation steps. Defaults to 500.
        data_dir: Path to the directory containing the atlas HDF5 file.
        batch_size: Mini-batch size. Defaults to 4.
        lr: Adam learning rate. Defaults to 1e-3.
        n_sub_points: Per-substructure target point count for the loss.
            Must be ≤ 78 (RVFW size in UK Biobank atlas). Defaults to 64.
        m: Number of coarse decoder patches. Defaults to 256.
        latent_dim: Latent space dimensionality. Defaults to 16.
        alpha_end: Final α value for the linear schedule. Defaults to 1.0.
        alpha_warmup: Steps over which α ramps from 0 to ``alpha_end``.
            Defaults to 200.
        cycle_steps: Steps per β cycle. Defaults to 100.
        beta_max: Peak β (KL weight). Defaults to 0.2.
        seed: Random seed for the dataset and torch RNG. Defaults to 0.
        save_figure: Whether to save the loss + schedule figure. Defaults to
            True.
        figure_path: Override the output path for the figure. Defaults to
            ``assets/validate_vae.png``.
        repeat_batch: If ``True``, reuse the first mini-batch for every step
            (useful for convergence smoke tests). Defaults to ``False``.

    Returns:
        Dict with keys:
        - ``"losses"``: list of total loss per step (float).
        - ``"coarse_losses"``: list of summed coarse Chamfer per step.
        - ``"dense_losses"``: list of summed dense Chamfer per step.
        - ``"alphas"``: list of α schedule values per step.
        - ``"betas"``: list of β schedule values per step.
    """
    torch.manual_seed(seed)

    # ------------------------------------------------------------------
    # Dataset — 2 batches of `batch_size` samples each (length = 2*batch_size)
    # ------------------------------------------------------------------
    from datasets.point_cloud_dataset import PointCloudDataset
    from models import (
        CyclicalSchedule,
        LinearSchedule,
        PointVAE,
        substructure_chamfer,
    )
    from models.loss import kl_divergence

    dataset = PointCloudDataset(
        data_dir=str(data_dir),
        length=2 * batch_size,
        seed=seed,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    if repeat_batch:
        fixed_batch = next(iter(loader))
        data_iter = itertools.repeat(fixed_batch)
    else:
        data_iter = itertools.cycle(loader)

    # ------------------------------------------------------------------
    # Model, optimiser, schedules
    # ------------------------------------------------------------------
    n_points = dataset[0][0].shape[-1]  # e.g. 5660
    model = PointVAE(n_points=n_points, latent_dim=latent_dim, m=m)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr)

    alpha_sched = LinearSchedule(
        alpha_start=0.0, alpha_end=alpha_end, warmup_steps=alpha_warmup
    )
    beta_sched = CyclicalSchedule(beta_max=beta_max, cycle_steps=cycle_steps)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    losses: list[float] = []
    coarse_losses: list[float] = []
    dense_losses: list[float] = []
    alphas: list[float] = []
    betas: list[float] = []

    for step in range(n_steps):
        ed, _es = next(data_iter)  # ed: (B, 4, N)

        alpha = alpha_sched.get(step)
        beta = beta_sched.get(step)

        # Per-substructure target: (B, 4, n_sub_points, 3)
        target = split_by_substructure(ed, n_sub_points=n_sub_points)

        coarse, dense, mu, logvar = model(ed)

        # Decompose loss components for logging
        recon_coarse = substructure_chamfer(coarse, target)
        recon_dense = substructure_chamfer(dense, target)
        kl = kl_divergence(mu, logvar)
        total = recon_coarse + alpha * recon_dense + beta * kl

        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.append(total.item())
        coarse_losses.append(recon_coarse.item())
        dense_losses.append(recon_dense.item())
        alphas.append(alpha)
        betas.append(beta)

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    if save_figure:
        _save_figure(
            losses=losses,
            coarse_losses=coarse_losses,
            dense_losses=dense_losses,
            alphas=alphas,
            betas=betas,
            figure_path=figure_path,
        )

    return {
        "losses": losses,
        "coarse_losses": coarse_losses,
        "dense_losses": dense_losses,
        "alphas": alphas,
        "betas": betas,
    }


def _save_figure(
    losses: list[float],
    coarse_losses: list[float],
    dense_losses: list[float],
    alphas: list[float],
    betas: list[float],
    figure_path: str | Path | None = None,
) -> None:
    """Save the 2-panel loss + schedule figure to ``assets/``."""
    import matplotlib.pyplot as plt

    steps = list(range(len(losses)))
    path = Path(figure_path) if figure_path else _ASSETS_DIR / "validate_vae.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Panel 1: loss curves
    ax1.plot(steps, losses, label="Total loss", linewidth=2)
    ax1.plot(steps, coarse_losses, label="Coarse Chamfer", linestyle="--")
    ax1.plot(steps, dense_losses, label="Dense Chamfer", linestyle=":")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss Curves")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Panel 2: schedule values
    ax2.plot(steps, alphas, label="α (reconstruction weight)", linewidth=2)
    ax2.plot(steps, betas, label="β (KL weight)", linestyle="--")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Schedule Value")
    ax2.set_title("Annealing Schedules")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = run()
    print(f"Final loss: {result['losses'][-1]:.4f}")
