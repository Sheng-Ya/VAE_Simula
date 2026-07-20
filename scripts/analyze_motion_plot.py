"""Motion-magnitude context + direction test + reconstruction render for the
2026-07-20 (latent=32) run. Run from repo root with PYTHONPATH=repo root.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE
from models.loss import density_aware_chamfer_distance

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


def sub_pts(t, b, label):
    return t[b, :3, t[b, 3, :] == label].T


def stack_sub(t, label):
    return torch.stack([sub_pts(t, b, label) for b in range(t.shape[0])], 0)


def main() -> None:
    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    # --- coordinate scale ---
    ed0, es0 = ds[0]
    xyz = ed0[:3]
    print("Coordinate range (ED sample 0):")
    for a, ax in enumerate("xyz"):
        print(f"  {ax}: [{xyz[a].min():.1f}, {xyz[a].max():.1f}]  span={xyz[a].max()-xyz[a].min():.1f}")
    print(f"  bbox diagonal ~ {torch.linalg.norm(xyz.max(1).values - xyz.min(1).values):.1f} (units, ~mm)\n")

    # --- true ED->ES motion magnitude (ED and ES share point ordering) ---
    print("True ED->ES per-point displacement magnitude (units ~mm):")
    disp = {n: [] for n in NAMES.values()}
    for ed, es in loader:
        for label in LABELS:
            d = torch.linalg.norm(stack_sub(ed, label) - stack_sub(es, label), dim=-1)
            disp[NAMES[label]].append(d.reshape(-1))
    all_d = []
    for n in NAMES.values():
        v = torch.cat(disp[n])
        all_d.append(v)
        print(f"  {n:4s} mean={v.mean():.2f}  median={v.median():.2f}  p90={v.quantile(0.9):.2f}  max={v.max():.2f}")
    v = torch.cat(all_d)
    print(f"  ALL  mean={v.mean():.2f}  median={v.median():.2f}  p90={v.quantile(0.9):.2f}  max={v.max():.2f}\n")

    # --- model: does the prediction move toward ES (vs staying at ED)? ---
    ckpt = torch.load("checkpoints/2026-07-20_1509/best.pt", map_location=DEVICE)
    cfg = ckpt["config"]
    n_points = ds[0][0].shape[-1]
    model = PointVAE(n_points=n_points, latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print("Direction test: DCD(pred, ES) should be < DCD(pred, ED) if it learned motion")
    to_es = to_ed = 0.0
    nb = 0
    with torch.no_grad():
        for ed, es in loader:
            ed, es = ed.to(DEVICE), es.to(DEVICE)
            _, dense, _, _ = model(ed)
            for i, label in enumerate(LABELS):
                to_es += density_aware_chamfer_distance(dense[:, i], stack_sub(es, label), 0.10).item()
                to_ed += density_aware_chamfer_distance(dense[:, i], stack_sub(ed, label), 0.10).item()
            nb += 1
    print(f"  DCD(pred,ES)={to_es/nb:.3f}   DCD(pred,ED)={to_ed/nb:.3f}   "
          f"(pred is closer to {'ES' if to_es < to_ed else 'ED'})\n")

    # --- render reconstruction (raw dense, no flattering NN filter) ---
    ed, es = next(iter(loader))
    with torch.no_grad():
        _, dense, _, _ = model(ed[:1].to(DEVICE))
    ed_np = ed[0, :3].T.cpu().numpy()
    es_np = es[0, :3].T.cpu().numpy()
    pred_np = dense[0].reshape(-1, 3).cpu().numpy()

    fig = plt.figure(figsize=(16, 4))
    titles = ["ED input (GT)", "ES target (GT)", f"ES pred RAW ({pred_np.shape[0]} pts)", "Overlay ES(blue)/pred(orange)"]
    data = [ed_np, es_np, pred_np, None]
    for k in range(4):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        if k < 3:
            ax.scatter(data[k][:, 0], data[k][:, 1], data[k][:, 2], s=1,
                       c="tab:blue" if k < 2 else "tab:orange", alpha=0.35)
        else:
            ax.scatter(es_np[:, 0], es_np[:, 1], es_np[:, 2], s=1, c="tab:blue", alpha=0.4)
            ax.scatter(pred_np[:, 0], pred_np[:, 1], pred_np[:, 2], s=1, c="tab:orange", alpha=0.2)
        ax.set_title(titles[k], fontsize=10)
        for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            lim(-60, 60)
    out = Path("checkpoints/2026-07-20_1509/analysis_reconstruction.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
