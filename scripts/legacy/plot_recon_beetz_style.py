"""Render one test case in the style of Beetz et al. 2025 Fig. 3A:
translucent, substructure-coloured point clouds. Columns:
ED input (GT) | ES input (GT) | ES prediction (our model) | ES GT vs pred overlay.

Beetz colours 3 substructures (LV endo=purple, LV epi=green shell, RV endo=red).
We have 4 (LV, RV, RVFW, EPI); EPI is the translucent green outer shell, RVFW gets
its own blue (Beetz doesn't model it). Run from repo root, PYTHONPATH=.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "T:/ukb-shape-vae/checkpoints/2026-07-21_1720_dwc_finetune/best.pt"
OUT = "checkpoints/2026-07-21_1720_dwc_finetune_beetz_style.png"
SAMPLE = 0
ELEV, AZIM = 8, -88

# (label, name, colour, alpha, size) — matching Beetz Fig. 3A palette.
SUBS = [
    (4.0, "EPI",  "forestgreen", 0.16, 4),   # translucent outer shell
    (1.0, "LV",   "purple",      0.50, 5),
    (2.0, "RV",   "crimson",     0.45, 5),
    (3.0, "RVFW", "royalblue",   0.75, 7),
]


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T.cpu().numpy()


def draw(ax, get_pts, title, density_match_to=None):
    """get_pts(label)->(P,3). If density_match_to given, subsample to those counts."""
    for l, name, c, a, s in SUBS:
        p = get_pts(l)
        if density_match_to is not None:
            q = density_match_to(l)
            if len(p) > len(q) > 0:
                idx = np.random.default_rng(0).choice(len(p), len(q), replace=False)
                p = p[idx]
        ax.scatter(*p.T, s=s, c=c, alpha=a, edgecolors="none", label=name)
    ax.set_title(title, fontsize=11)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect((1, 1, 1))
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        lim(-55, 55)
    ax.set_axis_off()


def main():
    ds = PointCloudDataset("data/", length=384, seed=42)
    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    cfg = ck["config"]
    model = PointVAE(n_points=ds[0][0].shape[-1], latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    ed, es = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))

    b = SAMPLE
    ed_gt = {l: sub(ed, b, l) for l, *_ in SUBS}
    es_gt = {l: sub(es, b, l) for l, *_ in SUBS}
    order = [1.0, 2.0, 3.0, 4.0]
    es_pred = {l: dense[b, order.index(l)].cpu().numpy() for l, *_ in SUBS}

    fig = plt.figure(figsize=(22, 6.8))
    ax1 = fig.add_subplot(1, 4, 1, projection="3d")
    draw(ax1, lambda l: ed_gt[l], "ED input (GT)")
    ax1.legend(loc="upper left", fontsize=8, markerscale=2)
    ax2 = fig.add_subplot(1, 4, 2, projection="3d")
    draw(ax2, lambda l: es_gt[l], "ES input (GT)")
    ax3 = fig.add_subplot(1, 4, 3, projection="3d")
    draw(ax3, lambda l: es_pred[l], "ES prediction (ours)", density_match_to=lambda l: es_gt[l])

    # 4th panel: honest overlay — GT grey, prediction coloured.
    ax4 = fig.add_subplot(1, 4, 4, projection="3d")
    for l, name, c, a, s in SUBS:
        g = es_gt[l]
        ax4.scatter(*g.T, s=3, c="lightgrey", alpha=0.25, edgecolors="none")
    for l, name, c, a, s in SUBS:
        p = es_pred[l]
        q = es_gt[l]
        if len(p) > len(q) > 0:
            idx = np.random.default_rng(0).choice(len(p), len(q), replace=False)
            p = p[idx]
        ax4.scatter(*p.T, s=s, c=c, alpha=a, edgecolors="none")
    ax4.set_title("ES: GT (grey) vs prediction (colour)", fontsize=11)
    ax4.view_init(elev=ELEV, azim=AZIM)
    ax4.set_box_aspect((1, 1, 1))
    for lim in (ax4.set_xlim, ax4.set_ylim, ax4.set_zlim):
        lim(-55, 55)
    ax4.set_axis_off()

    fig.suptitle(f"Beetz-style reconstruction — DWC best (epoch {ck.get('epoch')}), sample {SAMPLE}",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
