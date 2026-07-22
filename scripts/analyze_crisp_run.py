"""Geometric analysis of a `chamfer_crisp` run (per-substructure point budgets +
coordinate normalization -> the decoder returns LISTS, which `analyze_run.py`
cannot handle).

Reproduces the exact mm conventions used for the earlier runs so the numbers are
directly comparable to memory (Chamfer 2.62mm / DWC 2.59mm mean coverage):
  * coverage RMS = sqrt(mean_sub  E[ min_pred ||gt - pred||^2 ])   (target->pred)
  * precision RMS = sqrt(mean_sub E[ min_gt   ||pred - gt||^2 ])   (pred->target)
Also reports per-substructure predicted point count, radial spread ratio
(mean pred radius / mean GT radius; <1 = deflated heart), and pooled coverage
percentiles (median / p90) for the "honest" view.

Run from repo root:  .venv\\Scripts\\python.exe scripts\\analyze_crisp_run.py <ckpt>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from models import PointVAE  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Substructure name schemes: 4-label atlas, or the RVFW-merged 3-label MVD scheme
# (RVFW folded into RV -> {1=LV, 2=RV+free wall, 3=EPI}). Picked per-run from the
# checkpoint's merge_rvfw / substructure_labels config.
NAMES_4 = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}
NAMES_3 = {1.0: "LV", 2.0: "RV", 3.0: "EPI"}


def scheme(merge_rvfw: bool) -> tuple[list[float], dict[float, str]]:
    """(labels, names) for the merged 3-label or the full 4-label scheme."""
    names = NAMES_3 if merge_rvfw else NAMES_4
    return list(names), names


def sub_pts(t: torch.Tensor, b: int, label: float) -> torch.Tensor:
    return t[b, :3, t[b, 3, :] == label].T


def stack_sub(t: torch.Tensor, label: float) -> torch.Tensor:
    return torch.stack([sub_pts(t, b, label) for b in range(t.shape[0])], 0)


def nn_sq(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-point squared NN distances: (target->pred coverage, pred->target precision)."""
    d2 = torch.cdist(target, pred) ** 2  # (B, Q_tgt, P_pred)
    t2p = d2.min(2).values  # (B, Q_tgt) coverage
    p2t = d2.min(1).values  # (B, P_pred) precision
    return t2p, p2t


def as_list(dense):
    return ([dense[:, i] for i in range(dense.shape[1])]
            if torch.is_tensor(dense) else dense)


@torch.no_grad()
def evaluate(model: PointVAE, loader: DataLoader, labels: list, names: dict) -> dict:
    model.eval()
    cov = {n: [] for n in names.values()}
    prec = {n: [] for n in names.values()}
    spread = {n: dict(pred_r=0.0, gt_r=0.0, nb=0) for n in names.values()}
    pred_n = {n: 0 for n in names.values()}
    for ed, es in loader:
        ed, es = ed.to(DEVICE), es.to(DEVICE)
        _, dense, _, _ = model(ed)
        dense = as_list(dense)
        for i, label in enumerate(labels):
            n = names[label]
            tgt = stack_sub(es, label)  # (B, Q, 3)
            pred = dense[i]  # (B, P, 3)
            pred_n[n] = pred.shape[1]
            t2p, p2t = nn_sq(pred, tgt)
            cov[n].append(t2p.flatten().cpu())
            prec[n].append(p2t.flatten().cpu())
            # radial spread from each cloud's own centroid
            gt_r = (tgt - tgt.mean(1, keepdim=True)).norm(dim=-1).mean().item()
            pr_r = (pred - pred.mean(1, keepdim=True)).norm(dim=-1).mean().item()
            spread[n]["pred_r"] += pr_r
            spread[n]["gt_r"] += gt_r
            spread[n]["nb"] += 1
    out = {}
    for n in names.values():
        c = torch.cat(cov[n])
        p = torch.cat(prec[n])
        out[n] = dict(
            cover_rms=c.mean().sqrt().item(),
            prec_rms=p.mean().sqrt().item(),
            cover_med=c.sqrt().median().item(),
            cover_p90=torch.quantile(c.sqrt(), 0.90).item(),
            spread=spread[n]["pred_r"] / spread[n]["gt_r"],
            pred_n=pred_n[n],
            cov_sq_mean=c.mean().item(),
            prec_sq_mean=p.mean().item(),
        )
    return out


def load_model(ckpt_path: Path) -> tuple[PointVAE, dict]:
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ckpt.get("config", {})
    ld = cfg.get("latent_dim", 32)
    m_per_sub = cfg.get("m_per_sub")
    m = tuple(m_per_sub) if m_per_sub else cfg.get("m", 256)
    normalize = cfg.get("normalize_coords", False)
    merge = bool(cfg.get("merge_rvfw", False))
    ds0 = PointCloudDataset("data/", length=1, seed=0, merge_rvfw=merge)
    n_points = ds0[0][0].shape[-1]
    model = PointVAE(n_points=n_points, latent_dim=ld, m=m, normalize=normalize).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, dict(epoch=ckpt.get("epoch"), latent_dim=ld, m=m,
                       normalize=normalize, merge_rvfw=merge)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "checkpoints/2026-07-21_1956_chamfer_crisp/best.pt")
    print(f"device={DEVICE}\nckpt={ckpt}\n")
    model, info = load_model(ckpt)
    labels, names = scheme(info["merge_rvfw"])
    print(f"epoch={info['epoch']}  latent_dim={info['latent_dim']}  "
          f"m={info['m']}  normalize={info['normalize']}  "
          f"merge_rvfw={info['merge_rvfw']}\n")

    ds = PointCloudDataset("data/", length=384, seed=42, merge_rvfw=info["merge_rvfw"])
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    es0 = ds[0][1]
    gt_counts = {names[l]: int((es0[3] == l).sum()) for l in labels}

    res = evaluate(model, loader, labels, names)
    print(f"{'sub':5s} {'GTpts':>6s} {'predPts':>7s} {'coverRMS':>8s} "
          f"{'precRMS':>8s} {'covMed':>7s} {'covP90':>7s} {'spread':>7s}")
    for n in names.values():
        r = res[n]
        print(f"{n:5s} {gt_counts[n]:6d} {r['pred_n']:7d} {r['cover_rms']:8.2f} "
              f"{r['prec_rms']:8.2f} {r['cover_med']:7.2f} {r['cover_p90']:7.2f} "
              f"{r['spread']*100:6.0f}%")

    cover = np.sqrt(np.mean([res[n]["cov_sq_mean"] for n in res]))
    prec = np.sqrt(np.mean([res[n]["prec_sq_mean"] for n in res]))
    print(f"\nmean coverage RMS = {cover:.3f} mm    mean precision RMS = {prec:.3f} mm")
    print("(compare: Chamfer best 2.62 / DWC best 2.59 mm coverage; "
          "precision Chamfer 3.4 / DWC 3.32 mm)")


if __name__ == "__main__":
    main()
