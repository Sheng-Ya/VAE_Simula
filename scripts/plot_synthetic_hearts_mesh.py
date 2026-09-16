"""Gallery of synthetic healthy hearts as translucent SURFACE MESHES (not point
clouds) — matches the "common biventricular template mesh" slide aesthetic.

Same story as plot_synthetic_hearts.py (sample a PCA score -> matched ED+ES), but
rendered as solid shaded surfaces via PyVista so it reads as a fitted template mesh
at the point in the talk before point clouds are introduced: translucent salmon
epicardial shell + purple LV + crimson RV(+free wall). Layout: 12 ED (two rows)
over 12 ES (two rows), one shared camera scale so size/shape variety and the ED->ES
contraction are honest.

Synthetic atlas only (no patient data). Needs pyvista (already a dep). From root:
  .venv\\Scripts\\python.exe scripts\\plot_synthetic_hearts_mesh.py
  .venv\\Scripts\\python.exe scripts\\plot_synthetic_hearts_mesh.py --score-scale 1.6 --seed 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402

pv.OFF_SCREEN = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ukb import atlas, surface  # noqa: E402

# (mesh, colour RGB, opacity). EPI translucent shell added last for see-through.
EPI_RGB = (0.88, 0.60, 0.58)     # salmon pink
LV_RGB = (0.36, 0.11, 0.55)      # indigo/purple
RV_RGB = (0.66, 0.14, 0.19)      # brick crimson


def mesh_pv(name: str, phase_pts: np.ndarray) -> pv.PolyData:
    m = (surface.get_epi_mesh(phase_pts) if name == "EPI"
         else surface.get_chamber_mesh(name, phase_pts))
    f = m.cells[0].data.astype(np.int64)
    faces = np.hstack([np.full((len(f), 1), 3, dtype=np.int64), f]).ravel()
    return pv.PolyData(m.points, faces)


def heart_meshes(phase_pts: np.ndarray) -> dict[str, pv.PolyData]:
    return {n: mesh_pv(n, phase_pts) for n in ("LV", "RV", "RVFW", "EPI")}


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def anatomical_view(ref_pts: np.ndarray, flip_ud: bool, flip_lr: bool):
    """Camera (view direction, up) from anatomy so the long axis is vertical.

    ``up`` = LV long axis (apex<->base), ``view`` = normal to the (long axis, LV->RV)
    plane, so we look at the four-chamber face with LV/RV split left-right. Computed
    once on the mean shape and reused for every heart (shared atlas frame)."""
    lv = surface.get_chamber_mesh("LV", ref_pts).points
    rv = surface.get_chamber_mesh("RV", ref_pts).points
    A = _norm(np.linalg.svd(lv - lv.mean(0), full_matrices=False)[2][0])  # apex-base
    valve_c = ref_pts[5582:5729].mean(0)          # valve nodes ~ the base plane
    if np.dot(A, valve_c - lv.mean(0)) < 0:        # make A point apex -> base (up)
        A = -A
    R = _norm(rv.mean(0) - lv.mean(0))             # LV -> RV (septal, left-right)
    view = _norm(np.cross(A, R))                    # look along the AP normal
    if flip_ud:
        A = -A
    if flip_lr:
        view = -view
    return view, A


def render_heart(meshes: dict[str, pv.PolyData], radius: float, view: np.ndarray,
                 up: np.ndarray, px: int) -> np.ndarray:
    """One heart -> transparent RGBA image, centred on its own centroid at a fixed
    parallel-projection scale (so bigger hearts render bigger)."""
    centre = np.mean(meshes["EPI"].points, axis=0)
    pl = pv.Plotter(off_screen=True, window_size=(px, px))
    common = dict(smooth_shading=True, specular=0.15, diffuse=0.9, ambient=0.38)
    pl.add_mesh(meshes["RV"], color=RV_RGB, opacity=0.9, **common)
    pl.add_mesh(meshes["RVFW"], color=RV_RGB, opacity=0.9, **common)
    pl.add_mesh(meshes["LV"], color=LV_RGB, opacity=0.92, **common)
    pl.add_mesh(meshes["EPI"], color=EPI_RGB, opacity=0.30, **common)
    pl.enable_parallel_projection()
    pl.camera.focal_point = centre
    pl.camera.position = centre + view * radius * 5
    pl.camera.up = up
    pl.camera.parallel_scale = radius
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12, help="hearts per phase")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--score-scale", type=float, default=1.3,
                    help="N(0,1) PCA score multiplier (bigger = more variety)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--flip-ud", action="store_true", help="flip apex/base (up-down)")
    ap.add_argument("--flip-lr", action="store_true", help="flip LV/RV (left-right)")
    ap.add_argument("--px", type=int, default=900, help="per-heart render resolution")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--white-bg", action="store_true")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/latent_activity/synthetic_hearts_mesh_gallery.png"))
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    atlas_path = atlas.download_atlas("data/", all=False)
    n_modes = np.asarray(__import__("h5py").File(atlas_path, "r")["LATENT"]).size

    rng = np.random.default_rng(args.seed)
    scores = rng.standard_normal((args.n, n_modes)) * args.score_scale
    points = [atlas.generate_points(filename=atlas_path, score=s) for s in scores]

    # build all meshes, find the global radius so every cell shares one scale
    ed_meshes = [heart_meshes(p.ED) for p in points]
    es_meshes = [heart_meshes(p.ES) for p in points]
    radius = 0.0
    for ms in ed_meshes + es_meshes:
        c = np.mean(ms["EPI"].points, axis=0)
        radius = max(radius, float(np.abs(ms["EPI"].points - c).max()))
    radius *= 1.05
    ref = atlas.generate_points(filename=atlas_path, mode=-1).ED
    view, up = anatomical_view(ref, args.flip_ud, args.flip_lr)
    print(f"n={args.n}  scale={args.score_scale}  seed={args.seed}  "
          f"global radius={radius:.1f} mm")

    imgs = [[render_heart(ms, radius, view, up, args.px) for ms in block]
            for block in (ed_meshes, es_meshes)]

    block_rows = int(np.ceil(args.n / args.cols))
    nrow = 2 * block_rows
    fig = plt.figure(figsize=(args.cols * 2.6, nrow * 2.7))
    for phase, block in enumerate(imgs):
        base = phase * block_rows * args.cols
        for k, im in enumerate(block):
            ax = fig.add_subplot(nrow, args.cols, base + k + 1)
            ax.imshow(im)
            ax.set_axis_off()

    if not args.no_labels:
        fig.text(0.035, 0.74, "ED", fontsize=32, fontweight="bold", rotation=90,
                 va="center", ha="center")
        fig.text(0.035, 0.28, "ES", fontsize=32, fontweight="bold", rotation=90,
                 va="center", ha="center")
    fig.subplots_adjust(left=0.06, right=0.995, top=0.995, bottom=0.005,
                        wspace=0.0, hspace=0.0)
    fig.savefig(args.out, dpi=args.dpi, transparent=not args.white_bg)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
