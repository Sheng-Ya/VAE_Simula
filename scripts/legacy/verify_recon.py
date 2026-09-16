"""Sanity-check the reconstruction metric against the visual: is the predicted
ES cloud actually near the GT, or is the metric lying? Uses torch.cdist
(independent of analyze_run's expanded-distance formula) + centroids + bboxes.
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
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


def main():
    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    ck = torch.load("checkpoints/2026-07-20_2059/best.pt", map_location=DEVICE)
    cfg = ck["config"]
    model = PointVAE(n_points=ds[0][0].shape[-1], latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()

    ed, es = next(iter(loader))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))

    print("=== sample 0, per substructure (units ~mm) ===")
    for i, l in enumerate(LABELS):
        g = sub(es, 0, l).to(DEVICE)   # GT ES (Q,3)
        p = dense[0, i]                # pred (2048,3)
        D = torch.cdist(g, p)
        cover = D.min(1).values.pow(2).mean().sqrt().item()   # each GT -> nearest pred
        prec = D.min(0).values.pow(2).mean().sqrt().item()    # each pred -> nearest GT
        cdist = (g.mean(0) - p.mean(0)).norm().item()
        gb = f"[{g.min(0).values.cpu().numpy().round(0)}..{g.max(0).values.cpu().numpy().round(0)}]"
        pb = f"[{p.min(0).values.cpu().numpy().round(0)}..{p.max(0).values.cpu().numpy().round(0)}]"
        print(f"{NAMES[l]:4s} centroidDist={cdist:5.1f}  coverRMS={cover:5.1f}  precRMS={prec:5.1f}")
        print(f"      GT   centroid={g.mean(0).cpu().numpy().round(1)}  bbox={gb}")
        print(f"      pred centroid={p.mean(0).cpu().numpy().round(1)}  bbox={pb}")

    # whole-cloud sample 0
    g0 = es[0, :3].T.to(DEVICE)
    p0 = dense[0].reshape(-1, 3)
    print(f"\nsample 0 WHOLE cloud: GT centroid={g0.mean(0).cpu().numpy().round(1)} "
          f"pred centroid={p0.mean(0).cpu().numpy().round(1)} "
          f"centroidDist={(g0.mean(0)-p0.mean(0)).norm():.1f}")

    # 384-average via cdist (cross-check analyze_run's 6.84 / 5.20)
    covs, precs = [], []
    with torch.no_grad():
        for ed, es in loader:
            _, dense, _, _ = model(ed.to(DEVICE))
            for i, l in enumerate(LABELS):
                for b in range(ed.shape[0]):
                    g = sub(es, b, l).to(DEVICE)
                    p = dense[b, i]
                    D = torch.cdist(g, p)
                    covs.append(D.min(1).values.pow(2).mean().item())
                    precs.append(D.min(0).values.pow(2).mean().item())
    print(f"\n384-avg (cdist, independent): coverRMS={np.sqrt(np.mean(covs)):.2f} mm  "
          f"precRMS={np.sqrt(np.mean(precs)):.2f} mm")
    print("(analyze_run reported coverRMS=6.84, precRMS=5.20 — should match if the metric is correct)")


if __name__ == "__main__":
    main()
