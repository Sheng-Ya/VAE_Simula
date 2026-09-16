"""Does the model reconstruct sparse/thin regions worse than the dense bulk?
Correlates each GT point's reconstruction error (coverage) with its local point
density, and checks the RV outflow tract / RVOT (high-z) vs the RV bulk.
Run from repo root with PYTHONPATH=repo root.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
RADIUS = 5.0  # mm, neighbourhood for local density
RUN = "checkpoints/2026-07-21_1219_cached"


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


def main():
    ds = PointCloudDataset("data/", length=384, seed=42)
    ck = torch.load(f"{RUN}/best.pt", map_location=DEVICE)
    cfg = ck["config"]
    model = PointVAE(n_points=ds[0][0].shape[-1], latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    ed, es = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))

    covers, denss = [], []
    rv_cover, rv_z = [], []
    for b in range(ed.shape[0]):
        for i, l in enumerate(LABELS):
            g = sub(es, b, l).to(DEVICE)
            p = dense[b, i]
            cover = torch.cdist(g, p).min(1).values                 # per-GT-point error
            dens = (torch.cdist(g, g) < RADIUS).sum(1).float() - 1   # local density
            covers.append(cover.cpu())
            denss.append(dens.cpu())
            if l == 2.0:  # RV holds the outflow tract (RVOT) at high z
                rv_cover.append(cover.cpu())
                rv_z.append(g[:, 2].cpu())

    cover = torch.cat(covers).numpy()
    dens = torch.cat(denss).numpy()
    order = np.argsort(dens)
    print(f"Reconstruction error vs local density (neighbours within {RADIUS} mm):")
    for name, idx in zip(["sparsest 25%", "25-50%", "50-75%", "densest 25%"],
                         np.array_split(order, 4)):
        print(f"  {name:12s}  ~{dens[idx].mean():4.0f} neighbours  ->  error {cover[idx].mean():.2f} mm")

    rc = torch.cat(rv_cover).numpy()
    rz = torch.cat(rv_z).numpy()
    thr = np.percentile(rz, 85)
    print(f"\nRV outflow tract / RVOT (top 15% by height, z>{thr:.0f}mm):  "
          f"error {rc[rz > thr].mean():.2f} mm")
    print(f"RV bulk cavity wall (z<={thr:.0f}mm):                    "
          f"error {rc[rz <= thr].mean():.2f} mm")


if __name__ == "__main__":
    main()
