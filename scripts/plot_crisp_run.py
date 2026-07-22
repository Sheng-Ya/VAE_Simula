"""Generate the reconstruction plots for a `chamfer_crisp` run into one folder.

The crisp model uses per-substructure point budgets (decoder returns a LIST of 4
tensors) + coordinate normalization, so the existing plot scripts (which assume a
stacked tensor `dense[:, i]` and `m=cfg["m"]`) don't apply. This one loads the
crisp model correctly and writes:
  * beetz_style.png     - Beetz Fig-3A palette: ED GT | ES GT | ES pred | overlay
  * recon_honest.png    - density-matched overlay + cross-sections + coverage hist
  * per_substructure.png- each of the 4 substructures GT vs pred (density-matched)
  * metrics.txt         - per-substructure coverage/precision/spread table
  * loss_curves.png     - copied from the run folder (if present)

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\plot_crisp_run.py <ckpt> <out_dir>
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from models import PointVAE  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
ELEV, AZIM = 8, -88
SAMPLE = 0

# (label, name, colour, alpha, size) — Beetz Fig. 3A palette.
SUBS = [
    (4.0, "EPI",  "forestgreen", 0.16, 4),   # translucent outer shell
    (1.0, "LV",   "purple",      0.50, 5),
    (2.0, "RV",   "crimson",     0.45, 5),
    (3.0, "RVFW", "royalblue",   0.75, 7),
]
NAMES = {1.0: "LV endo", 2.0: "RV endo", 3.0: "RVFW", 4.0: "EPI (outer)"}


def sub_np(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T.cpu().numpy()


def sub_t(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


def as_list(dense):
    return [dense[:, i] for i in range(4)] if torch.is_tensor(dense) else dense


def load_model(ckpt_path: Path, n_points: int):
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ck.get("config", {})
    m_per_sub = cfg.get("m_per_sub")
    m = tuple(m_per_sub) if m_per_sub else cfg.get("m", 256)
    model = PointVAE(
        n_points=n_points, latent_dim=cfg.get("latent_dim", 32),
        m=m, normalize=cfg.get("normalize_coords", False),
    ).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck.get("epoch"), cfg.get("run_tag", "crisp")


def draw_3d(ax, get_pts, title, density_match=None):
    for l, name, c, a, s in SUBS:
        p = get_pts(l)
        if density_match is not None:
            q = density_match(l)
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


def plot_beetz(ed, es, pred_list, epoch, out: Path, label: str = "chamfer_crisp"):
    b = SAMPLE
    order = [1.0, 2.0, 3.0, 4.0]
    ed_gt = {l: sub_np(ed, b, l) for l, *_ in SUBS}
    es_gt = {l: sub_np(es, b, l) for l, *_ in SUBS}
    es_pred = {l: pred_list[order.index(l)][b].cpu().numpy() for l, *_ in SUBS}

    fig = plt.figure(figsize=(22, 6.8))
    ax1 = fig.add_subplot(1, 4, 1, projection="3d")
    draw_3d(ax1, lambda l: ed_gt[l], "ED input (GT)")
    ax1.legend(loc="upper left", fontsize=8, markerscale=2)
    ax2 = fig.add_subplot(1, 4, 2, projection="3d")
    draw_3d(ax2, lambda l: es_gt[l], "ES input (GT)")
    ax3 = fig.add_subplot(1, 4, 3, projection="3d")
    draw_3d(ax3, lambda l: es_pred[l], "ES prediction (ours)", density_match=lambda l: es_gt[l])

    ax4 = fig.add_subplot(1, 4, 4, projection="3d")
    for l, *_ in SUBS:
        ax4.scatter(*es_gt[l].T, s=3, c="lightgrey", alpha=0.25, edgecolors="none")
    for l, name, c, a, s in SUBS:
        p, q = es_pred[l], es_gt[l]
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

    fig.suptitle(f"Beetz-style reconstruction — {label} (epoch {epoch}), sample {SAMPLE}",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot_honest(es, pred_list, out: Path):
    b = SAMPLE
    gt = es[b, :3].T.cpu().numpy()
    pred = torch.cat([pred_list[i][b] for i in range(4)], 0).cpu().numpy()
    idx = np.random.default_rng(0).choice(len(pred), len(gt), replace=False)
    predc = pred[idx]

    fig = plt.figure(figsize=(18, 4.5))
    ax = fig.add_subplot(1, 4, 1, projection="3d")
    ax.computed_zorder = False  # honor draw order, keep pred on top of GT
    ax.scatter(*gt.T, s=2, c="tab:blue", alpha=0.25, zorder=1)
    ax.scatter(*predc.T, s=2, c="tab:orange", alpha=0.45, zorder=2)
    ax.set_title(f"Overlay, density-matched\nGT(blue) vs pred(orange), {len(gt)} pts each")
    for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        lim(-60, 60)

    for k, (axis, name, a, bb) in enumerate(
        [(2, "|z|<6mm  (x-y)", 0, 1), (0, "|x|<6mm  (y-z)", 1, 2)], start=2
    ):
        mg = np.abs(gt[:, axis]) < 6
        mp = np.abs(pred[:, axis]) < 6
        ax = fig.add_subplot(1, 4, k)
        ax.scatter(gt[mg, a], gt[mg, bb], s=5, c="tab:blue", alpha=0.5, label="GT")
        ax.scatter(pred[mp, a], pred[mp, bb], s=5, c="tab:orange", alpha=0.5, label="pred")
        ax.set_title(f"cross-section {name}")
        ax.set_aspect("equal")
        ax.legend(loc="upper right", fontsize=8)

    g, p = torch.tensor(gt), torch.tensor(pred)
    cover = torch.cdist(g, p).min(1).values.numpy()
    ax = fig.add_subplot(1, 4, 4)
    ax.hist(cover, bins=50, color="tab:green")
    ax.axvline(np.median(cover), color="k", ls="--")
    ax.set_title(f"each GT point -> nearest pred\nmedian={np.median(cover):.1f}  "
                 f"p90={np.percentile(cover, 90):.1f} mm")
    ax.set_xlabel("distance (mm)")

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot_per_sub(es, pred_list, out: Path, metrics_out: Path):
    b = SAMPLE
    lines = [f"{'substructure':13s} {'GT_n':>5s} {'pred_n':>6s} {'GTradius':>8s} "
             f"{'predradius':>10s} {'cover':>6s} {'prec':>6s}  (mm)"]
    fig = plt.figure(figsize=(18, 4.5))
    for i, l in enumerate(LABELS):
        g = sub_t(es, b, l)
        p = pred_list[i][b].cpu()
        gr = (g - g.mean(0)).norm(dim=1).mean().item()
        pr = (p - p.mean(0)).norm(dim=1).mean().item()
        D = torch.cdist(g, p)
        cover = D.min(1).values.pow(2).mean().sqrt().item()
        prec = D.min(0).values.pow(2).mean().sqrt().item()
        lines.append(f"{NAMES[l]:13s} {g.shape[0]:5d} {p.shape[0]:6d} {gr:8.1f} "
                     f"{pr:10.1f} {cover:6.1f} {prec:6.1f}")

        gn, pn = g.numpy(), p.numpy()
        idx = np.random.default_rng(0).choice(len(pn), min(len(gn), len(pn)), replace=False)
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.computed_zorder = False  # honor draw order, keep pred on top of GT
        ax.scatter(*gn.T, s=3, c="tab:blue", alpha=0.3, label="GT", zorder=1)
        ax.scatter(*pn[idx].T, s=3, c="tab:orange", alpha=0.5, label="pred", zorder=2)
        ax.set_title(f"{NAMES[l]}\ncover={cover:.1f}mm  spread {pr:.0f} vs GT {gr:.0f}mm")
        for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            lim(-60, 60)
        if i == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    metrics_out.write_text("\n".join(lines) + "\n")
    print(f"saved {out}")
    print(f"saved {metrics_out}")


def main():
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "T:/ukb-shape-vae/checkpoints/2026-07-21_1956_chamfer_crisp/best.pt")
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(
        "checkpoints/2026-07-21_1956_chamfer_crisp_plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE}\nckpt={ckpt}\nout_dir={out_dir}\n")

    ds = PointCloudDataset("data/", length=384, seed=42)
    loader = DataLoader(ds, batch_size=8, shuffle=False)
    model, epoch, tag = load_model(ckpt, ds[0][0].shape[-1])

    ed, es = next(iter(loader))
    with torch.no_grad():
        _, dense, _, _ = model(ed.to(DEVICE))
    pred_list = as_list(dense)

    plot_beetz(ed, es, pred_list, epoch, out_dir / "beetz_style.png", label=tag)
    plot_honest(es, pred_list, out_dir / "recon_honest.png")
    plot_per_sub(es, pred_list, out_dir / "per_substructure.png",
                 out_dir / "metrics.txt")

    src_curves = ckpt.parent / "loss_curves.png"
    if src_curves.exists():
        shutil.copy(src_curves, out_dir / "loss_curves.png")
        print(f"copied {src_curves} -> {out_dir / 'loss_curves.png'}")


if __name__ == "__main__":
    main()
