"""Why the disease meshes must be rigidly aligned before they reach the VAE.

The healthy PointVAE was trained only on the canonical UKBB atlas (sample-to-sample
rotation spread ~0.5 deg), so its encoder has no rotation tolerance and is NOT
rotation-equivariant: feed a rotated heart R.x and the network returns f(R.x), which
does not equal R.f(x). The predicted ES therefore drifts off the (equally rotated)
actual ES and the reconstruction error grows with the pose offset. That is why
``datasets/align.py`` ICP-rotates every MVD case into the atlas frame before scoring.

This produces ONE figure, ``rotation_sensitivity.png``: a controlled rotation sweep
on known-HEALTHY held-out atlas hearts. Each heart is rigidly rotated by a known
theta = 0..45 deg (averaged over several random axes) and re-scored, so the error
climbs from the healthy floor with theta on hearts that carry no disease at all.
Pose alone moves the metric, with no disease severity to confound it.

Earlier versions of this script also plotted two cohort panels (native offset vs
error, and a paired unrotated-vs-aligned delta). They measured the same effect on
real patients, but were confounded by disease severity and required patient data to
read; the controlled sweep makes the point on its own, so they were removed.

Reconstruction error and model loading reuse the production pipeline
(``scripts/ood_score.py``) so the y-axis is the same mean-coverage-RMS (mm) as the
real OOD run. The crisp beta=0.01 model is used (lowest healthy floor -> best
signal-to-noise), matching the recon-OOD channel.

Touches NO patient data — it reads only the synthetic atlas, so anyone can run it.

Run from repo root::

    .venv\\Scripts\\python.exe scripts\\rotation_sensitivity.py
    .venv\\Scripts\\python.exe scripts\\rotation_sensitivity.py --ckpt <path> --n-hearts 32
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))   # repo root (datasets/, models/)
sys.path.insert(0, str(_SCRIPTS))          # sibling scripts (ood_score)

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from ood_score import (  # noqa: E402  -- reuse the production metric + loader
    DEFAULT_RECON,
    DEVICE,
    load_model,
    predict_es,
    recon_error_one,
)


# ---------------------------------------------------------------------------
# Rigid-rotation helpers (pose only; applied to ED and ES together to preserve
# the ED->ES motion, exactly as datasets/align.py does for the ICP alignment).
# ---------------------------------------------------------------------------

def rotation_matrix(angle_deg: float, axis: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of exactly ``angle_deg`` about ``axis`` (geodesic angle)."""
    axis = axis / (np.linalg.norm(axis) or 1.0)
    th = np.radians(angle_deg)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rotate_pair(ed: torch.Tensor, es: torch.Tensor, R: np.ndarray
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate an ED/ES ``(4, N)`` pair by ``R`` about ED's centroid (motion-preserving)."""
    c = ed[:3].T.numpy().mean(0)

    def apply(t: torch.Tensor) -> torch.Tensor:
        xyz = t[:3].T.numpy()
        xyz_r = ((xyz - c) @ R.T + c).T.astype(np.float32)
        out = t.clone()
        out[:3] = torch.from_numpy(np.ascontiguousarray(xyz_r))
        return out

    return apply(ed), apply(es)


@torch.no_grad()
def recon_rms(model, ed: torch.Tensor, es: torch.Tensor) -> float:
    """Mean coverage RMS (mm) of the model's predicted ES vs actual ES for one case."""
    pred_list, _ = predict_es(model, ed[None])
    return recon_error_one(pred_list, es)["cover_rms"]


# ---------------------------------------------------------------------------
# The controlled sweep
# ---------------------------------------------------------------------------

def synthetic_sweep(model, angles: np.ndarray, n_hearts: int, n_axes: int,
                    seed: int) -> dict:
    """Impose a controlled rotation on healthy atlas hearts; error vs theta.

    For each held-out healthy heart (already in the atlas frame) and each angle, the
    ED/ES pair is rigidly rotated by that angle about ``n_axes`` random axes and
    re-scored. Returns mean/std recon error per angle across hearts x axes.
    """
    ds = PointCloudDataset("data/", length=n_hearts, seed=seed, merge_rvfw=True)
    rng = np.random.default_rng(seed)
    axes = [rng.normal(size=3) for _ in range(n_axes)]

    grid = np.zeros((len(angles), n_hearts * n_axes))
    for h in range(n_hearts):
        ed, es = ds[h]
        for ai, ang in enumerate(angles):
            for xi, axis in enumerate(axes):
                R = rotation_matrix(float(ang), axis) if ang > 0 else np.eye(3)
                ed_r, es_r = rotate_pair(ed, es, R)
                grid[ai, h * n_axes + xi] = recon_rms(model, ed_r, es_r)
        print(f"  healthy heart {h + 1}/{n_hearts} swept")
    return dict(angles=angles, mean=grid.mean(1), std=grid.std(1),
                floor=float(grid[0].mean()))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def make_figure(sweep: dict, out: Path, mvd_range: tuple[float, float] = (3.0, 20.0)
                ) -> None:
    """One headline panel: recon error against imposed rotation on healthy hearts."""
    m, sd, ang = sweep["mean"], sweep["std"], sweep["angles"]
    floor = sweep["floor"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))

    # the band of pose offsets the real MVD meshes actually arrive with
    ax.axvspan(*mvd_range, color="tab:orange", alpha=0.12, zorder=0)

    ax.fill_between(ang, m - sd, m + sd, color="tab:blue", alpha=0.2,
                    label="±1 std over hearts × axes")
    ax.plot(ang, m, "-o", color="tab:blue", lw=2, label="mean reconstruction error")
    ax.axhline(floor, color="tab:green", ls="--", lw=1.4,
               label=f"healthy floor (aligned) = {floor:.2f} mm")

    # annotate once the data has set the scale, otherwise the label lands off-axes
    top = ax.get_ylim()[1]
    ax.text(np.mean(mvd_range), top * 0.76, "observed MVD\npose offsets",
            ha="center", va="top", fontsize=8.5, color="darkorange")
    i20 = int(np.argmin(np.abs(ang - mvd_range[1])))
    ax.annotate(f"{m[i20]:.1f} mm at {ang[i20]:.0f}°\n(a healthy heart, unaligned)",
                xy=(ang[i20], m[i20]), xytext=(ang[i20] + 6, m[i20] - 2.2),
                fontsize=8.5, color="dimgray",
                arrowprops=dict(arrowstyle="->", color="dimgray", lw=1))

    ax.set_xlabel("imposed rotation θ (deg)")
    ax.set_ylabel("reconstruction error — mean coverage RMS (mm)")
    ax.set_title("Pose alone inflates reconstruction error\n"
                 "healthy hearts, rigidly rotated by a known angle", fontsize=12)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {out}")


def write_csv(sweep: dict, out_dir: Path) -> None:
    p = out_dir / "rotation_synthetic.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta_deg", "recon_mean_mm", "recon_std_mm"])
        for a, m, s in zip(sweep["angles"], sweep["mean"], sweep["std"]):
            w.writerow([f"{a:.1f}", f"{m:.3f}", f"{s:.3f}"])
    print(f"saved {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=DEFAULT_RECON,
                    help="recon model checkpoint (default: crisp beta=0.01)")
    ap.add_argument("--out-dir", default="checkpoints/ood_results")
    ap.add_argument("--angles", type=float, nargs="*",
                    default=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45],
                    help="imposed rotation grid (deg)")
    ap.add_argument("--n-hearts", type=int, default=24,
                    help="healthy held-out hearts in the sweep")
    ap.add_argument("--n-axes", type=int, default=6,
                    help="random rotation axes averaged per angle")
    ap.add_argument("--seed", type=int, default=20260807)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE}\nckpt={args.ckpt}\nout_dir={out_dir}\n")

    model, info = load_model(Path(args.ckpt))
    if not info["merge_rvfw"]:
        raise SystemExit("checkpoint must be a 3-label (merge_rvfw=True) model.")
    print(f"model: epoch {info['epoch']}  beta {info['beta']}  "
          f"merge_rvfw {info['merge_rvfw']}\n")

    print("controlled rotation sweep on healthy held-out hearts ...")
    sweep = synthetic_sweep(model, np.array(args.angles, dtype=float),
                            args.n_hearts, args.n_axes, args.seed)
    print("  theta:  " + "  ".join(f"{a:.0f}={m:.2f}"
          for a, m in zip(sweep["angles"], sweep["mean"])))

    make_figure(sweep, out_dir / "rotation_sensitivity.png")
    write_csv(sweep, out_dir)

    rise = sweep["mean"][-1] - sweep["floor"]
    print(f"\nRESULT: {sweep['floor']:.2f} mm at 0 deg -> {sweep['mean'][-1]:.2f} mm at "
          f"{sweep['angles'][-1]:.0f} deg (+{rise:.2f} mm from pose alone).")


if __name__ == "__main__":
    main()
