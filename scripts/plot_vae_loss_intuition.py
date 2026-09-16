"""Two intuition figures for the VAE loss slide:  L_total = L_recon + beta * L_KL.

  (1) vae_recon_error_intuition.png  — what L_reconstruction measures: the distance
      between a shape and its decoded reconstruction (nearest-neighbour / Chamfer
      matching lines), shown as a good vs a poor reconstruction.

  (2) vae_latent_beta_intuition.png  — what beta * L_KL does: as beta grows the KL
      term pulls the latent codes toward the prior N(0, I); the latent goes from
      scattered off-prior islands with gaps to a smooth blob that fills the prior.

Pure schematic (no data/checkpoint). From repo root:
  .venv\\Scripts\\python.exe scripts\\plot_vae_loss_intuition.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

GT_COLOR = "#1f77b4"      # true / input shape
REC_COLOR = "#ff7f0e"     # reconstruction
ERR_CMAP = "YlOrRd"


def ventricle(n, rng, deform=None, noise=0.0, phase=0.0):
    """n points on a rounded ventricle-like closed contour (optionally deformed)."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False) + phase
    r = 1 + 0.12 * np.cos(2 * t) + 0.06 * np.sin(3 * t)
    xy = np.stack([1.0 * r * np.sin(t), 1.3 * r * np.cos(t)], 1)
    if deform is not None:
        xy = xy @ np.asarray(deform).T
    if noise:
        xy = xy + rng.normal(0, noise, xy.shape)
    return xy


def _match_lines(a, b):
    """For each point in a, its nearest point in b: (segments, distances)."""
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    j = d.argmin(1)
    seg = np.stack([a, b[j]], 1)
    return seg, d[np.arange(len(a)), j]


def draw_recon_panel(ax, gt, rec, title):
    seg, dist = _match_lines(gt, rec)
    vmax = 0.9
    lc = LineCollection(seg, array=dist, cmap=ERR_CMAP, norm=plt.Normalize(0, vmax),
                        linewidths=2.2, zorder=1)
    ax.add_collection(lc)
    ax.fill(*gt.T, color=GT_COLOR, alpha=0.10, zorder=0)
    ax.scatter(*gt.T, s=34, color=GT_COLOR, zorder=3, label="input shape")
    ax.scatter(*rec.T, s=34, color=REC_COLOR, marker="^", zorder=3,
               label="reconstruction")
    ax.set_title(f"{title}\n$L_{{recon}}$ = {dist.mean():.2f}  (mean match distance)",
                 fontsize=12)
    ax.set_aspect("equal")
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-2.4, 2.4)
    ax.axis("off")
    return lc


def make_recon_fig(out: Path, dpi: int, transparent: bool):
    rng = np.random.default_rng(1)
    gt = ventricle(40, rng)
    good = ventricle(34, rng, noise=0.045, phase=0.05) + [0.03, 0.02]
    bad = ventricle(34, rng, deform=[[1.25, 0.35], [0.0, 0.62]], noise=0.10) + [0.25, -0.15]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.6))
    draw_recon_panel(axes[0], gt, good, "good reconstruction")
    lc = draw_recon_panel(axes[1], gt, bad, "poor reconstruction")
    axes[0].legend(loc="upper right", fontsize=10, frameon=False)
    cb = fig.colorbar(lc, ax=axes, shrink=0.72, pad=0.02, location="right")
    cb.set_label("per-point error", fontsize=10)
    fig.suptitle(r"$L_{\mathrm{Reconstruction}}$:  how far the decoded shape is from "
                 r"the input  (nearest-neighbour / Chamfer distance)", fontsize=13)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", transparent=transparent)
    plt.close(fig)
    print(f"wrote {out}")


def latent_codes(beta, rng, k=5, per=90):
    """Toy 2-D latent: k shape-clusters whose means shrink to 0 and whose spread
    grows as beta increases, so large beta -> ~ N(0, I) (fills the prior)."""
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False) + 0.4
    dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
    shrink = 1.0 / (1.0 + 3.2 * beta)            # cluster-mean radius factor
    spread = 0.20 + 0.55 * beta / (beta + 0.25)  # within-cluster std grows with beta
    pts, lab = [], []
    for i, d in enumerate(dirs):
        mean = 3.3 * shrink * d
        pts.append(mean + rng.normal(0, spread, (per, 2)))
        lab += [i] * per
    return np.concatenate(pts), np.array(lab)


def draw_latent_panel(ax, beta, rng):
    pts, lab = latent_codes(beta, rng)
    for r in (1, 2):                              # prior N(0, I): 1- and 2-sigma
        ax.add_patch(Circle((0, 0), r, fill=False, ls="--", ec="0.45", lw=1.2, zorder=1))
    ax.scatter(*pts.T, c=lab, cmap="tab10", s=9, alpha=0.75, edgecolors="none",
               vmin=0, vmax=9, zorder=2)
    ax.set_title(rf"$\beta = {beta:g}$", fontsize=14)
    ax.set_aspect("equal")
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-4.2, 4.2)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("0.7")


def make_latent_fig(out: Path, dpi: int, transparent: bool):
    betas = [0.0, 0.05, 0.3, 1.0]
    tags = ["recon only: islands,\ngaps, off-prior", "starts contracting",
            "merging toward prior", "smooth, fills\nprior $N(0,I)$"]
    fig, axes = plt.subplots(1, len(betas), figsize=(4.0 * len(betas), 5.0))
    rng = np.random.default_rng(3)
    for ax, b, tag in zip(axes, betas, tags):
        draw_latent_panel(ax, b, rng)
        ax.set_xlabel(tag, fontsize=10.5)
    fig.text(0.5, 0.94, "increasing  " + r"$\beta \cdot L_{KL}$" +
             "   pulls the latent toward the prior  " + r"$N(0, I)$  " + r"$\longrightarrow$",
             ha="center", fontsize=13)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.10, wspace=0.08)
    fig.savefig(out, dpi=dpi, transparent=transparent)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--white-bg", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/latent_activity"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    transp = not args.white_bg
    make_recon_fig(args.out_dir / "vae_recon_error_intuition.png", args.dpi, transp)
    make_latent_fig(args.out_dir / "vae_latent_beta_intuition.png", args.dpi, transp)


if __name__ == "__main__":
    main()
