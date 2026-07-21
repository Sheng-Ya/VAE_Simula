"""Per-substructure GT-vs-pred: is the prediction actually covering the
epicardium/endocardium, or clumping in the septum? Prints spread stats and
plots each of the 4 substructures separately (density-matched).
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
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV endo", 2.0: "RV endo", 3.0: "RVFW", 4.0: "EPI (outer)"}
RUN = "checkpoints/2026-07-21_1219_cached"


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


def main():
    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    ck = torch.load(f"{RUN}/best.pt", map_location=DEVICE)
    cfg = ck["config"]
    model = PointVAE(n_points=ds[0][0].shape[-1], latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    ed, es = next(iter(loader))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))

    print(f"{'substructure':13s} {'GT_n':>5s} {'pred_n':>6s} {'GTradius':>8s} {'predradius':>10s} "
          f"{'cover':>6s} {'prec':>6s}  (mm)")
    fig = plt.figure(figsize=(18, 4.5))
    for i, l in enumerate(LABELS):
        g = sub(es, 0, l)                      # (Q,3) GT
        p = dense[0, i].cpu()                  # (2048,3) pred
        gr = (g - g.mean(0)).norm(dim=1).mean().item()   # GT spread from centroid
        pr = (p - p.mean(0)).norm(dim=1).mean().item()   # pred spread
        D = torch.cdist(g, p)
        cover = D.min(1).values.pow(2).mean().sqrt().item()
        prec = D.min(0).values.pow(2).mean().sqrt().item()
        print(f"{NAMES[l]:13s} {g.shape[0]:5d} {p.shape[0]:6d} {gr:8.1f} {pr:10.1f} "
              f"{cover:6.1f} {prec:6.1f}")

        gn = g.numpy()
        pn = p.numpy()
        idx = np.random.default_rng(0).choice(len(pn), min(len(gn), len(pn)), replace=False)
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.scatter(*gn.T, s=3, c="tab:blue", alpha=0.35, label="GT")
        ax.scatter(*pn[idx].T, s=3, c="tab:orange", alpha=0.35, label="pred")
        ax.set_title(f"{NAMES[l]}\ncover={cover:.1f}mm  spread {pr:.0f} vs GT {gr:.0f}mm")
        for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            lim(-60, 60)
        if i == 0:
            ax.legend(fontsize=8)

    out = Path(f"{RUN}/per_substructure.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
