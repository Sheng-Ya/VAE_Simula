from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.structures import TrainingHistory


def split_by_substructure(
    x: torch.Tensor,
    n_sub_points: int = 64,
) -> torch.Tensor:
    """Split a ``(B, 4, N)`` point cloud into a per-substructure target.

    Channel 3 of ``x`` contains integer region labels: LV=1, RV=2, RVFW=3,
    EPI=4.  For each substructure the corresponding xyz coordinates (channels
    0–2) are selected and randomly subsampled to exactly ``n_sub_points``
    points.

    Args:
        x: Float tensor of shape ``(B, 4, N)`` — channels x, y, z, label.
        n_sub_points: Number of points to sample per substructure. Must be ≤
            the size of the smallest substructure in ``x`` (RVFW ≈ 78 in the
            UK Biobank atlas). Defaults to 64.

    Returns:
        Float tensor of shape ``(B, 4, n_sub_points, 3)``.
    """
    B = x.shape[0]
    result = torch.zeros(B, 4, n_sub_points, 3, device=x.device, dtype=x.dtype)
    for b in range(B):
        for i, label in enumerate([1.0, 2.0, 3.0, 4.0]):
            mask = x[b, 3, :] == label
            pts = x[b, :3, mask].T  # (P_i, 3)
            n_avail = pts.shape[0]
            k = min(n_avail, n_sub_points)
            idx = torch.randperm(n_avail)[:k]
            result[b, i, :k] = pts[idx]
    return result


def plot_losses(
    history: TrainingHistory,
    save_path: str | Path | None = None,
    skip_initial: int = 1,
) -> plt.Figure:
    """Plot training and validation loss curves and optionally save to file.

    Args:
        history: :class:`TrainingHistory` with per-epoch recon, kl, and total
            losses for train and validation splits.
        save_path: Optional path to save the figure. If omitted, the figure
            is only returned (not saved).
        skip_initial: Leading epochs to omit so the untrained epoch-1 spike
            (a huge recon/KL outlier) doesn't compress the y-axis. Defaults to
            1; set to 0 to plot every epoch.

    Returns:
        The :class:`matplotlib.figure.Figure` object.
    """
    # Omit the first `skip_initial` epochs: the untrained epoch-1 model gives a
    # huge recon/KL spike that would otherwise compress the whole y-axis.
    s = max(0, skip_initial)
    train_epochs = history["train_epochs"][s:]
    val_epochs = history["val_epochs"][s:]

    # Reconstruction and KL live on very different scales (and their absolute
    # magnitude depends on the loss: bounded DCD ~10 vs Chamfer mm^2 ~100s), so
    # plot them on two auto-scaled panels rather than one fixed-range axis. The
    # old single axis had ax.set_ylim(0, 100), which hid the Chamfer curves.
    fig, (ax_r, ax_k) = plt.subplots(1, 2, figsize=(13, 5))

    ax_r.plot(train_epochs, history["train_recon"][s:], label="Train recon", color="tab:blue")
    ax_r.plot(val_epochs, history["val_recon"][s:], label="Val recon", color="tab:blue", linestyle="--")
    ax_r.plot(train_epochs, history["train_loss"][s:], label="Train total", color="tab:green", alpha=0.6)
    ax_r.plot(val_epochs, history["val_loss"][s:], label="Val total", color="tab:green", linestyle="--", alpha=0.6)
    ax_r.set_xlabel("Epoch")
    ax_r.set_ylabel("Reconstruction loss")
    ax_r.set_title("Reconstruction (+ total)")
    ax_r.legend()
    ax_r.grid(True, alpha=0.3)

    ax_k.plot(train_epochs, history["train_kl"][s:], label="Train KL", color="tab:orange")
    ax_k.plot(val_epochs, history["val_kl"][s:], label="Val KL", color="tab:orange", linestyle="--")
    ax_k.set_xlabel("Epoch")
    ax_k.set_ylabel("KL divergence")
    ax_k.set_title("KL")
    ax_k.legend()
    ax_k.grid(True, alpha=0.3)

    fig.suptitle("Training and Validation Loss" + (f"  (from epoch {s + 1})" if s else ""))
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Loss plot saved to {save_path}")

    plt.close(fig)
    # return fig


def plot_reconstruction_comparison(
    gt: torch.Tensor | np.ndarray,
    recon: torch.Tensor | np.ndarray,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Plots the full ground truth point cloud next to the full reconstructed point cloud.

    Args:
        gt: Ground truth full point cloud for a single sample.
            Expected shape: ``(4, N)`` — channels x, y, z, label.
        recon: Reconstructed full point cloud for a single sample.
            Expected shape: ``(4, N)`` — channels x, y, z, label.
        save_path: Optional path to save the figure.

    Returns:
        The matplotlib Figure object.
    """
    # Detach tensors and convert to numpy if necessary
    if isinstance(gt, torch.Tensor):
        gt = gt.detach().cpu().numpy()
    if isinstance(recon, torch.Tensor):
        recon = recon.detach().cpu().numpy()

    fig = plt.figure(figsize=(16, 8))

    ax1 = fig.add_subplot(121, projection="3d")
    ax1.set_title("Ground Truth Point Cloud")

    ax2 = fig.add_subplot(122, projection="3d")
    ax2.set_title("Reconstructed Point Cloud")

    # Plot all xyz points from the full point cloud
    ax1.scatter(
        xs=gt[0, :],
        ys=gt[1, :],
        zs=gt[2, :],
        s=15,
        c=gt[3, :],
        cmap="tab10",
        alpha=0.8,
    )

    ax2.scatter(
        xs=recon[0, :],
        ys=recon[1, :],
        zs=recon[2, :],
        s=15,
        c=recon[3, :],
        cmap="tab10",
        alpha=0.8,
    )

    for ax in [ax1, ax2]:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=20, azim=-60)

    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Comparison plot saved to {save_path}")
    else:
        plt.show()

    return fig
