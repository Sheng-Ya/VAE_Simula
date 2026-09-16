"""PCA traversal of the UKBB atlas — the *linear* twin of the VAE latent traversal.

The companion figure (``plot_latent_traversal_beetz.py``) walks the PointVAE's
*learned* latent modes. This one walks the atlas's *linear* PCA modes directly —
i.e. the healthy shape space the VAE is trained on. Each cell is a real atlas
heart reconstructed from a single PCA score:

    shape = MU + k · sqrt(LATENT[m]) · COEFF[m]     (all other modes at 0)

so column k ∈ {-3, 0, +3} is exactly ±3 population S.D. along principal
component m (mode=-1 = the mean shape), matching the ±3 SD columns of the VAE
figure. By default the top-3 components are shown (9 hearts total).

Rendering matches the VAE figure's beetz_style palette / view / point sizes:
LV purple / RV(+free wall) crimson / EPI translucent green shell (3-label MVD
scheme). Only the synthetic UKBB atlas is used — no patient data — so it is safe
to run directly.

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\plot_pca_traversal_atlas.py
  .venv\\Scripts\\python.exe scripts\\plot_pca_traversal_atlas.py --phase es --n-comp 3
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

from ukb import atlas  # noqa: E402
from ukb.pointcloud import get_point_cloud  # noqa: E402

ELEV, AZIM = 8, -88

# 3-label MVD scheme after merging RVFW into RV. index -> (name, colour, alpha, size)
STYLE_3 = {1: ("LV", "purple", 0.50, 5), 2: ("RV", "crimson", 0.45, 5),
           3: ("EPI", "forestgreen", 0.18, 4)}
ORDER_3 = [3, 1, 2]  # translucent EPI shell drawn first
STRUCTURAL = (1, 2, 3, 4)


def merge_rvfw(labels: np.ndarray) -> np.ndarray:
    """4-label atlas {1 LV,2 RV,3 RVFW,4 EPI} -> 3-label {1 LV,2 RV+FW,3 EPI}."""
    m = labels.copy()
    m[labels == 3] = 2  # RVFW -> RV
    m[labels == 4] = 3  # EPI  -> 3 (contiguous)
    return m


def substructures(points: np.ndarray) -> dict[int, np.ndarray]:
    """One atlas phase (N,3) -> {label: (P_i,3)} for the 3 merged structures."""
    coords, labels, _ = get_point_cloud(points)
    keep = np.isin(labels, STRUCTURAL)
    coords, labels = coords[keep], merge_rvfw(labels[keep])
    return {s: coords[labels == s] for s in STYLE_3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["ed", "es"], default="es",
                    help="cardiac phase to render (both are coupled in each PCA mode)")
    ap.add_argument("--n-comp", type=int, default=3, help="top PCA components (rows)")
    ap.add_argument("--sd", type=float, default=3.0, help="+/- how many SDs")
    ap.add_argument("--dpi", type=int, default=300, help="output resolution")
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/latent_activity/pca_traversal_atlas.png"))
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    atlas_path = atlas.download_atlas("data/", all=False)
    import h5py
    with h5py.File(atlas_path, "r") as f:
        explained = np.asarray(f["EXPLAINED"]).flatten()  # % variance per mode

    dims = list(range(args.n_comp))
    offsets = [-args.sd, 0.0, args.sd]
    col_titles = [f"−{args.sd:g} SD", "Mean", f"+{args.sd:g} SD"]

    # Build every traversal cell: mode m at std k (k=0 -> mean via mode=-1).
    cells = []
    for m in dims:
        for off in offsets:
            pts = atlas.generate_points(
                filename=atlas_path,
                mode=(-1 if off == 0.0 else m),
                std=off,
            )
            phase = pts.ED if args.phase == "ed" else pts.ES
            cells.append(substructures(phase))

    # shared cubic axis limits across every cell (honest morph comparison)
    allpts = np.concatenate([p for cell in cells for p in cell.values()], 0)
    lo, hi = allpts.min(), allpts.max()
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    nrow = len(dims)
    fig = plt.figure(figsize=(3.7 * 3, 3.4 * nrow))
    for r, m in enumerate(dims):
        for c in range(3):
            cell = cells[r * 3 + c]
            ax = fig.add_subplot(nrow, 3, r * 3 + c + 1, projection="3d")
            for s in ORDER_3:
                name, col, a, sz = STYLE_3[s]
                ax.scatter(*cell[s].T, s=sz, c=col, alpha=a, edgecolors="none",
                           label=name if (r == 0 and c == 0) else None)
            ax.view_init(elev=ELEV, azim=AZIM)
            ax.set_box_aspect((1, 1, 1))
            for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                lim(lo, hi)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(col_titles[c], fontsize=13, pad=0)
            if c == 0:
                ax.text2D(-0.08, 0.5,
                          f"PC {m + 1}\n({explained[m]:.1f}% var)",
                          transform=ax.transAxes, rotation=90, va="center",
                          ha="center", fontsize=11)
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=STYLE_3[s][1],
                          label=STYLE_3[s][0]) for s in STYLE_3]
    fig.legend(handles=handles, loc="upper left", fontsize=9, markerscale=1.4)
    phase_name = "ED" if args.phase == "ed" else "ES"
    fig.suptitle(
        f"UKBB atlas PCA traversal ±{args.sd:g} SD — the linear healthy shape "
        f"space the VAE trains on\neach cell = {phase_name} atlas heart at "
        f"MU ± {args.sd:g}·SD along one principal component, others at the mean",
        fontsize=12)
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"components: {[m + 1 for m in dims]}  "
          f"var%: {[round(float(explained[m]), 1) for m in dims]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
