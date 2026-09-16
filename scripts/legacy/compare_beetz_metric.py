"""Recompute a crisp run's reconstruction error the way Beetz et al. (2025)
report it, so the numbers are directly comparable to their Fig. 3B.

Beetz reports the *symmetric* Chamfer distance (eq. 4) as a MEAN of Euclidean
nearest-neighbour distances, per substructure & phase, and quotes medians ~1-1.5mm
(below the 1.8mm voxel size). Crucially he models only 3 SMOOTH substructures
(LV endo, RV endo, LV epi) — NO RVFW / outflow tube — on an autoencoding task.

Our usual `analyze_crisp_run.py` reports RMS (sqrt of mean squared distance),
one-directional, over all 4 substructures — which is a larger, tail-sensitive
number. This script reports BOTH so the gap is attributable, and prints a
"Beetz-comparable" subset (LV, RV, EPI only).

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\compare_beetz_metric.py <ckpt>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from models import PointVAE  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}
BEETZ_SUBS = {"LV", "RV", "EPI"}  # Beetz models LV endo, RV endo, LV epi — no RVFW


def sub_pts(t, b, label):
    return t[b, :3, t[b, 3, :] == label].T


def as_list(dense):
    return [dense[:, i] for i in range(4)] if torch.is_tensor(dense) else dense


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    # collect Euclidean NN distances both directions, per substructure
    cov = {n: [] for n in NAMES.values()}   # GT -> pred (coverage)
    prec = {n: [] for n in NAMES.values()}  # pred -> GT (precision)
    for ed, es in loader:
        ed = ed.to(DEVICE)
        es = es.to(DEVICE)
        _, dense, _, _ = model(ed)
        dense = as_list(dense)
        for i, label in enumerate(LABELS):
            n = NAMES[label]
            for b in range(ed.shape[0]):
                g = sub_pts(es, b, label)
                p = dense[i][b]
                d = torch.cdist(g, p)  # Euclidean
                cov[n].append(d.min(1).values.cpu())
                prec[n].append(d.min(0).values.cpu())
    out = {}
    for n in NAMES.values():
        c = torch.cat(cov[n])
        p = torch.cat(prec[n])
        sym = torch.cat([c, p])  # pooled both directions
        out[n] = dict(
            cd_mean=0.5 * (c.mean().item() + p.mean().item()),  # Beetz symmetric mean CD
            median=sym.median().item(),
            cov_mean=c.mean().item(),
            prec_mean=p.mean().item(),
        )
    return out


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ck.get("config", {})
    m_ps = cfg.get("m_per_sub")
    m = tuple(m_ps) if m_ps else cfg.get("m", 256)
    ds0 = PointCloudDataset("data/", length=1, seed=0)
    model = PointVAE(n_points=ds0[0][0].shape[-1], latent_dim=cfg.get("latent_dim", 32),
                     m=m, normalize=cfg.get("normalize_coords", False)).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    return model, ck.get("epoch"), cfg.get("run_tag", "?")


def main():
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "T:/ukb-shape-vae/checkpoints/2026-07-21_1956_chamfer_crisp/best.pt")
    model, epoch, tag = load_model(ckpt)
    print(f"device={DEVICE}\nckpt={ckpt}\nrun={tag}  epoch={epoch}\n")

    ds = PointCloudDataset("data/", length=384, seed=42)
    res = evaluate(model, DataLoader(ds, batch_size=8, shuffle=False))

    print(f"{'sub':6s} {'CDmean':>7s} {'median':>7s}   "
          f"(cov {'mean':>5s} / prec {'mean':>5s})   [Beetz-style, Euclidean, mm]")
    for n in NAMES.values():
        r = res[n]
        star = "" if n in BEETZ_SUBS else "  <- not modelled by Beetz"
        print(f"{n:6s} {r['cd_mean']:7.2f} {r['median']:7.2f}   "
              f"(cov {r['cov_mean']:5.2f} / prec {r['prec_mean']:5.2f}){star}")

    allm = np.mean([res[n]["cd_mean"] for n in NAMES.values()])
    beetz = np.mean([res[n]["cd_mean"] for n in NAMES.values() if n in BEETZ_SUBS])
    allmed = np.mean([res[n]["median"] for n in NAMES.values()])
    beetzmed = np.mean([res[n]["median"] for n in NAMES.values() if n in BEETZ_SUBS])
    print(f"\nsymmetric mean CD  — all 4 subs: {allm:.2f} mm | "
          f"Beetz's 3 (LV,RV,EPI): {beetz:.2f} mm")
    print(f"per-sub median     — all 4 subs: {allmed:.2f} mm | "
          f"Beetz's 3 (LV,RV,EPI): {beetzmed:.2f} mm")
    print("\n(Beetz 2025 Fig. 3B: per-substructure medians ~1.0-1.5mm, "
          "mean CD < 1.8mm voxel size, autoencoding, 3 smooth substructures.)")


if __name__ == "__main__":
    main()
