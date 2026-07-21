"""One-off diagnostic for the 2026-07-20 HPC run (latent_dim=32) vs the
2026-07-16 run (latent_dim=16).

Separates three things the training TSV conflates:
  * the DCD training metric (bounded, density-penalised),
  * true geometric error in mm (plain Chamfer, both directions),
  * the DCD "floor" forced by the decoder over-generating points.

Run from repo root:  .venv\\Scripts\\python.exe scripts\\analyze_run.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE
from models.loss import density_aware_chamfer_distance

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}
DCD_ALPHA = 0.10


def sub_pts(t: torch.Tensor, b: int, label: float) -> torch.Tensor:
    """(P,3) points of one substructure for one sample."""
    return t[b, :3, t[b, 3, :] == label].T


def stack_sub(t: torch.Tensor, label: float) -> torch.Tensor:
    """(B,P,3) for a substructure (equal count across the batch)."""
    return torch.stack([sub_pts(t, b, label) for b in range(t.shape[0])], 0)


def geom_chamfer(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Return (pred->tgt, tgt->pred) mean squared NN distances (raw units)."""
    pred_sq = (pred**2).sum(-1, keepdim=True)
    tgt_sq = (target**2).sum(-1, keepdim=True)
    cross = torch.bmm(pred, target.transpose(1, 2))
    d2 = (pred_sq + tgt_sq.transpose(1, 2) - 2 * cross).clamp(min=0.0)
    p2t = d2.min(2).values.mean().item()   # pred precision (off-surface spread)
    t2p = d2.min(1).values.mean().item()   # target coverage
    return p2t, t2p


@torch.no_grad()
def evaluate(model: PointVAE, loader: DataLoader) -> dict:
    model.eval()
    acc = {n: dict(dcd_c=0.0, dcd_d=0.0, p2t=0.0, t2p=0.0) for n in NAMES.values()}
    nb = 0
    for ed, es in loader:
        ed, es = ed.to(DEVICE), es.to(DEVICE)
        coarse, dense, _, _ = model(ed)
        for i, label in enumerate(LABELS):
            tgt = stack_sub(es, label)
            n = NAMES[label]
            acc[n]["dcd_c"] += density_aware_chamfer_distance(coarse[:, i], tgt, DCD_ALPHA).item()
            acc[n]["dcd_d"] += density_aware_chamfer_distance(dense[:, i], tgt, DCD_ALPHA).item()
            p2t, t2p = geom_chamfer(dense[:, i], tgt)
            acc[n]["p2t"] += p2t
            acc[n]["t2p"] += t2p
        nb += 1
    for n in acc:
        for k in acc[n]:
            acc[n][k] /= nb
    return acc


@torch.no_grad()
def baselines_and_floor(loader: DataLoader) -> dict:
    """No-motion DCD and the DCD floor from over-generation (perfect geometry)."""
    out = {n: dict(nomotion=0.0, floor_c=0.0, floor_d=0.0) for n in NAMES.values()}
    nb = 0
    g = torch.Generator(device=DEVICE)
    for ed, es in loader:
        ed, es = ed.to(DEVICE), es.to(DEVICE)
        for label in LABELS:
            n = NAMES[label]
            ed_s, es_s = stack_sub(ed, label), stack_sub(es, label)
            out[n]["nomotion"] += density_aware_chamfer_distance(ed_s, es_s, DCD_ALPHA).item()
            # Perfect-geometry clouds that only over-generate points: resample the
            # target itself up to the decoder's coarse (256) / dense (4096) counts.
            B, Q, _ = es_s.shape
            for key, cnt in (("floor_c", 256), ("floor_d", 4096)):
                idx = torch.randint(0, Q, (B, cnt), generator=g, device=DEVICE)
                resampled = torch.gather(es_s, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
                out[n][key] += density_aware_chamfer_distance(resampled, es_s, DCD_ALPHA).item()
        nb += 1
    for n in out:
        for k in out[n]:
            out[n][k] /= nb
    return out


def load_model(ckpt_path: Path) -> tuple[PointVAE, dict]:
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    cfg = ckpt.get("config", {})
    ld, m = cfg.get("latent_dim", 16), cfg.get("m", 256)
    ds0 = PointCloudDataset("data/", length=1, seed=0)
    n_points = ds0[0][0].shape[-1]
    model = PointVAE(n_points=n_points, latent_dim=ld, m=m).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, {"epoch": ckpt.get("epoch"), "latent_dim": ld, "m": m}


def main() -> None:
    print(f"device={DEVICE}\n")
    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    # point counts per substructure
    es0 = ds[0][1]
    counts = {NAMES[l]: int((es0[3] == l).sum()) for l in LABELS}
    print("Ground-truth point counts per substructure:", counts)
    print("Decoder emits: coarse=256, dense=4096 points PER substructure\n")

    print("=== DCD floor from over-generation (PERFECT geometry, only wrong count) ===")
    fl = baselines_and_floor(loader)
    tot_floor_d = sum(fl[n]["floor_d"] for n in fl)
    tot_floor_c = sum(fl[n]["floor_c"] for n in fl)
    tot_nomo = sum(fl[n]["nomotion"] for n in fl)
    for n in NAMES.values():
        print(f"  {n:4s}  no-motion DCD={fl[n]['nomotion']:.3f}   "
              f"floor(coarse256)={fl[n]['floor_c']:.3f}  floor(dense4096)={fl[n]['floor_d']:.3f}")
    print(f"  SUM   no-motion={tot_nomo:.3f}   floor_coarse={tot_floor_c:.3f}  floor_dense={tot_floor_d:.3f}")
    print(f"  -> best possible training recon (coarse+dense floor) ~= {tot_floor_c + tot_floor_d:.3f}\n")

    for tag, ckpt in (
        ("Exp3 chamfer CACHED    ", Path("checkpoints/2026-07-21_1219_cached/best.pt")),
        ("Exp3 chamfer uncached  ", Path("checkpoints/2026-07-21_1035/best.pt")),
        ("Exp2 dcd.004 m=128 z32", Path("checkpoints/2026-07-20_2059/best.pt")),
        ("Exp1 dcd.10  m=256 z32", Path("checkpoints/2026-07-20_1509/best.pt")),
        ("Exp0 dcd.10  m=256 z16", Path("checkpoints/2026-07-16_2028/checkpoint_epoch_99.pt")),
    ):
        if not ckpt.exists():
            print(f"[skip] {ckpt} not found\n")
            continue
        model, info = load_model(ckpt)
        res = evaluate(model, loader)
        tot_dcd = sum(res[n]["dcd_c"] + res[n]["dcd_d"] for n in res)
        print(f"=== {tag}  (epoch {info['epoch']}, latent_dim={info['latent_dim']}) ===")
        print(f"{'sub':5s} {'DCD_c':>7s} {'DCD_d':>7s} | "
              f"{'coverRMS':>8s} {'precRMS':>8s}   (mm)")
        for n in NAMES.values():
            r = res[n]
            print(f"{n:5s} {r['dcd_c']:7.3f} {r['dcd_d']:7.3f} | "
                  f"{np.sqrt(r['t2p']):8.2f} {np.sqrt(r['p2t']):8.2f}")
        cover = np.sqrt(np.mean([res[n]["t2p"] for n in res]))
        prec = np.sqrt(np.mean([res[n]["p2t"] for n in res]))
        print(f"  total DCD (coarse+dense) = {tot_dcd:.3f}   [test.py convention]")
        print(f"  mean coverage RMS = {cover:.2f} mm   mean precision RMS = {prec:.2f} mm\n")


if __name__ == "__main__":
    main()
