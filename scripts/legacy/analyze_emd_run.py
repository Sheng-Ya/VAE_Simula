"""Compare the EMD fine-tune against the Chamfer best on mm-geometry metrics.

The training TSV logs EMD transport cost, which is NOT comparable to the
Chamfer recon number. This evaluates both checkpoints on the same held-out
synthetic set and prints, per substructure and overall:
  * coverage RMS  (GT -> pred, does the pred reach the true surface)
  * precision RMS (pred -> GT, is the pred on-surface / not sprayed)
  * spread ratio  (pred mean radius / GT mean radius; <1 = deflated)
plus the density-bias check (error vs local point density) and the
RV outflow tract (RVOT)-vs-bulk error that motivated trying EMD.

Run from repo root:  .venv\\Scripts\\python.exe scripts\\analyze_emd_run.py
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
RADIUS = 5.0  # mm neighbourhood for local density

RUNS = {
    "Chamfer best (Exp3)": "checkpoints/2026-07-21_1219_cached/best.pt",
    "EMD fine-tune": "T:/ukb-shape-vae/checkpoints/2026-07-21_1359_emd_finetune/best.pt",
    "DWC fine-tune": "T:/ukb-shape-vae/checkpoints/2026-07-21_1720_dwc_finetune/best.pt",
}


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


def load_model(path, n_points):
    ck = torch.load(path, map_location=DEVICE, weights_only=False)
    cfg = ck["config"]
    m = PointVAE(n_points=n_points, latent_dim=cfg["latent_dim"], m=cfg["m"]).to(DEVICE)
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    return m, ck.get("epoch"), cfg


@torch.no_grad()
def geom_stats(model, loader):
    """Per-substructure coverage/precision RMS + spread ratio over the loader."""
    acc = {n: dict(t2p=0.0, p2t=0.0, gr=0.0, pr=0.0, gn=0, pn=0) for n in NAMES.values()}
    nb = 0
    for ed, es in loader:
        ed = ed.to(DEVICE)
        _, dense, _, _ = model(ed)
        for i, l in enumerate(LABELS):
            n = NAMES[l]
            B = ed.shape[0]
            t2p = p2t = gr = pr = 0.0
            for b in range(B):
                g = sub(es, b, l).to(DEVICE)   # (Q,3) GT
                p = dense[b, i]                # (2048,3) pred
                D = torch.cdist(g, p)
                t2p += D.min(1).values.pow(2).mean().item()   # coverage
                p2t += D.min(0).values.pow(2).mean().item()   # precision
                gr += (g - g.mean(0)).norm(dim=1).mean().item()
                pr += (p - p.mean(0)).norm(dim=1).mean().item()
            acc[n]["t2p"] += t2p / B
            acc[n]["p2t"] += p2t / B
            acc[n]["gr"] += gr / B
            acc[n]["pr"] += pr / B
            acc[n]["gn"] = int((es[0, 3] == l).sum())
            acc[n]["pn"] = dense.shape[2]
        nb += 1
    for n in acc:
        for k in ("t2p", "p2t", "gr", "pr"):
            acc[n][k] /= nb
    return acc


@torch.no_grad()
def density_bias(model, ds):
    """Error vs local density (first batch of 8) + tube-vs-bulk on the RV."""
    ed, es = next(iter(DataLoader(ds, batch_size=8, shuffle=False)))
    _, dense, _, _ = model(ed.to(DEVICE))
    covers, denss, rv_cover, rv_z = [], [], [], []
    for b in range(ed.shape[0]):
        for i, l in enumerate(LABELS):
            g = sub(es, b, l).to(DEVICE)
            p = dense[b, i]
            cover = torch.cdist(g, p).min(1).values
            dens = (torch.cdist(g, g) < RADIUS).sum(1).float() - 1
            covers.append(cover.cpu())
            denss.append(dens.cpu())
            if l == 2.0:
                rv_cover.append(cover.cpu())
                rv_z.append(g[:, 2].cpu())
    cover = torch.cat(covers).numpy()
    dens = torch.cat(denss).numpy()
    order = np.argsort(dens)
    quart = {}
    for name, idx in zip(["sparsest", "25-50%", "50-75%", "densest"], np.array_split(order, 4)):
        quart[name] = (dens[idx].mean(), cover[idx].mean())
    rc = torch.cat(rv_cover).numpy()
    rz = torch.cat(rv_z).numpy()
    thr = np.percentile(rz, 85)
    return quart, rc[rz > thr].mean(), rc[rz <= thr].mean(), thr


def main():
    print(f"device={DEVICE}\n")
    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    n_points = ds[0][0].shape[-1]

    results = {}
    for tag, path in RUNS.items():
        model, epoch, cfg = load_model(path, n_points)
        gs = geom_stats(model, loader)
        qb = density_bias(model, ds)
        results[tag] = (epoch, cfg, gs, qb)

    for tag, (epoch, cfg, gs, _) in results.items():
        print(f"=== {tag}  (epoch {epoch}, latent_dim={cfg['latent_dim']}, m={cfg['m']}) ===")
        print(f"{'sub':5s} {'GT_n':>5s} {'pred_n':>6s} {'cover':>6s} {'prec':>6s} "
              f"{'GTrad':>6s} {'predrad':>7s} {'spread%':>7s}")
        for n in NAMES.values():
            r = gs[n]
            print(f"{n:5s} {r['gn']:5d} {r['pn']:6d} {np.sqrt(r['t2p']):6.2f} "
                  f"{np.sqrt(r['p2t']):6.2f} {r['gr']:6.1f} {r['pr']:7.1f} "
                  f"{100*r['pr']/r['gr']:6.0f}%")
        cover = np.sqrt(np.mean([gs[n]["t2p"] for n in gs]))
        prec = np.sqrt(np.mean([gs[n]["p2t"] for n in gs]))
        print(f"  mean coverage RMS = {cover:.2f} mm   mean precision RMS = {prec:.2f} mm\n")

    print("=== density bias (error vs local density) & RV outflow tract (RVOT) ===")
    for tag, (_, _, _, (quart, tube, bulk, thr)) in results.items():
        print(f"  {tag}:")
        for name, (d, e) in quart.items():
            print(f"     {name:9s}  ~{d:4.0f} neighbours -> {e:.2f} mm")
        print(f"     RV tube (z>{thr:.0f}) {tube:.2f} mm  vs  RV bulk {bulk:.2f} mm\n")


if __name__ == "__main__":
    main()
