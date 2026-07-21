"""Honest reconstruction plot for the EMD fine-tune (density-matched overlay +
thin cross-sections + coverage histogram), saved into checkpoints/.
Run from repo root with PYTHONPATH=repo root.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "T:/ukb-shape-vae/checkpoints/2026-07-21_1359_emd_finetune/best.pt"
OUT = "checkpoints/2026-07-21_1359_emd_finetune_recon_honest.png"


def main():
    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    cfg = ck["config"]
    model = PointVAE(n_points=ds[0][0].shape[-1], latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    ed, es = next(iter(loader))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))
    gt = es[0, :3].T.cpu().numpy()
    pred = dense[0].reshape(-1, 3).cpu().numpy()
    idx = np.random.default_rng(0).choice(len(pred), len(gt), replace=False)
    predc = pred[idx]

    fig = plt.figure(figsize=(18, 4.5))
    fig.suptitle(f"EMD fine-tune reconstruction (epoch {ck.get('epoch')}, "
                 f"latent_dim={cfg['latent_dim']}, m={cfg['m']})", fontsize=12)

    ax = fig.add_subplot(1, 4, 1, projection="3d")
    ax.scatter(*gt.T, s=2, c="tab:blue", alpha=0.3)
    ax.scatter(*predc.T, s=2, c="tab:orange", alpha=0.3)
    ax.set_title(f"Overlay, density-matched\nGT(blue) vs pred(orange), {len(gt)} pts each")
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        lim(-60, 60)

    for k, (axis, name, a, b) in enumerate(
        [(2, "|z|<6mm  (x-y)", 0, 1), (0, "|x|<6mm  (y-z)", 1, 2)], start=2
    ):
        mg = np.abs(gt[:, axis]) < 6
        mp = np.abs(pred[:, axis]) < 6
        ax = fig.add_subplot(1, 4, k)
        ax.scatter(gt[mg, a], gt[mg, b], s=5, c="tab:blue", alpha=0.5, label="GT")
        ax.scatter(pred[mp, a], pred[mp, b], s=5, c="tab:orange", alpha=0.5, label="pred")
        ax.set_title(f"cross-section {name}")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=8)

    g, p = torch.tensor(gt), torch.tensor(pred)
    cover = torch.cdist(g, p).min(1).values.numpy()
    ax = fig.add_subplot(1, 4, 4)
    ax.hist(cover, bins=50, color="tab:green")
    ax.axvline(np.median(cover), color="k", ls="--")
    ax.set_title(f"each GT point -> nearest pred\nmedian={np.median(cover):.1f}  p90={np.percentile(cover,90):.1f} mm")
    ax.set_xlabel("distance (mm)")

    out = Path(OUT)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out.resolve()}")


if __name__ == "__main__":
    main()
