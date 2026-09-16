"""Gallery of synthetic healthy hearts sampled from the UKBB PCA shape+motion model.

Illustrates the training-data story: the ED and ES meshes were concatenated and PCA
run across the cohort, so one score vector encodes BOTH anatomy and the ED->ES
motion. Sampling a score and back-projecting gives a matched (ED, ES) pair. This
lays out many such samples — 12 ED (two rows) above 12 ES (two rows) — each a
different plausible healthy heart, all on one shared scale so size/shape variety AND
the ED->ES contraction read honestly. Style matches the frame montages: LV purple /
RV crimson / EPI green point clouds.

Sampling (default ``pca``): score ~ N(0, scale^2) per mode -> ``generate_points``
applies sqrt(LATENT), i.e. textbook sampling of the shape model. ``--sampling
dataset`` instead reproduces PointCloudDataset's raw training distribution (which
extra-scales by sqrt(EXPLAINED) and is heavily over-dispersed — see the module note).

Synthetic atlas only (no patient data) -> safe to run directly. From repo root:
  .venv\\Scripts\\python.exe scripts\\plot_synthetic_hearts.py
  .venv\\Scripts\\python.exe scripts\\plot_synthetic_hearts.py --n 12 --score-scale 1.3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402

ELEV, AZIM = 8, -88
# 3-label palette (label -> name, colour, alpha, size); EPI shell drawn first.
STYLE = {1: ("LV", "purple", 0.55, 5), 2: ("RV", "crimson", 0.50, 5),
         3: ("EPI", "forestgreen", 0.16, 4)}
ORDER = [3, 1, 2]


def sub_pts(t, label):
    return t[:3, t[3] == label].T.numpy()


def sample_hearts(n, method, scale, seed):
    """List of ``n`` coupled (ed, es) (4, N) tensors from the atlas PCA model."""
    ds = PointCloudDataset("data/", length=n, seed=seed, merge_rvfw=True)
    if method == "pca":
        # proper PCA sampling: pass N(0,1)*scale so generate_points' sqrt(LATENT) is
        # the ONLY variance scaling (drops the dataset's extra sqrt(EXPLAINED)).
        rng = np.random.default_rng(seed)
        n_modes = ds._scores.shape[1]
        ds._scores = (rng.standard_normal((n, n_modes)) * scale).astype(ds._scores.dtype)
    return [ds[i] for i in range(n)]


def own_radius(heart):
    """Max point distance from a heart's own centroid (its half-size)."""
    p = np.concatenate([sub_pts(heart, s) for s in STYLE], 0)
    return float(np.abs(p - p.mean(0)).max())


def draw(ax, heart, radius, zoom):
    """One heart, centred in its own cell at a shared scale (radius = biggest heart)
    so sizes stay honest while every heart fills the cell like the mesh gallery."""
    p = np.concatenate([sub_pts(heart, s) for s in STYLE], 0)
    center = p.mean(0)
    for s in ORDER:
        _name, col, a, sz = STYLE[s]
        ax.scatter(*sub_pts(heart, s).T, s=sz, c=col, alpha=a, edgecolors="none")
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_proj_type("ortho")            # flat (parallel) projection like the mesh render
    ax.set_box_aspect((1, 1, 1), zoom=zoom)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_axis_off()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12, help="hearts per phase")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--sampling", choices=["pca", "dataset"], default="pca")
    ap.add_argument("--score-scale", type=float, default=1.3,
                    help="pca mode: N(0,1) score multiplier (bigger = more variety)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--zoom", type=float, default=1.6,
                    help="fill factor per cell (bigger = hearts fill more of the cell)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--white-bg", action="store_true",
                    help="opaque white background (default: transparent)")
    ap.add_argument("--no-labels", action="store_true", help="drop the ED/ES labels")
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/latent_activity/synthetic_hearts_gallery.png"))
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    hearts = sample_hearts(args.n, args.sampling, args.score_scale, args.seed)
    eds = [h[0] for h in hearts]
    ess = [h[1] for h in hearts]

    # shared scale = the biggest heart's half-size; each heart is centred in its own
    # cell (matches the mesh gallery), so sizes stay honest and every cell is filled.
    radius = max(own_radius(t) for t in eds + ess) * 1.04

    block_rows = int(np.ceil(args.n / args.cols))     # rows per phase (=2 for 12/6)
    nrow = 2 * block_rows
    fig = plt.figure(figsize=(args.cols * 2.6, nrow * 2.7))
    for phase, clouds in enumerate((eds, ess)):        # 0 = ED block, 1 = ES block
        base = phase * block_rows * args.cols
        for k, heart in enumerate(clouds):
            ax = fig.add_subplot(nrow, args.cols, base + k + 1, projection="3d")
            draw(ax, heart, radius, args.zoom)

    if not args.no_labels:
        fig.text(0.035, 0.72, "ED", fontsize=32, fontweight="bold", rotation=90,
                 va="center", ha="center")
        fig.text(0.035, 0.26, "ES", fontsize=32, fontweight="bold", rotation=90,
                 va="center", ha="center")
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=STYLE[s][1],
                          label=STYLE[s][0]) for s in STYLE]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=12,
               markerscale=1.6, frameon=False, bbox_to_anchor=(0.55, 0.995))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.95, bottom=0.005,
                        wspace=0.0, hspace=0.0)
    fig.savefig(args.out, dpi=args.dpi, transparent=not args.white_bg)
    plt.close(fig)
    print(f"sampling={args.sampling}  scale={args.score_scale}  n={args.n}  "
          f"seed={args.seed}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
