"""Beetz-2022 Figure-5-style latent traversal, rendered in our beetz_style palette.

Beetz Fig. 5 shows the effect of walking each individual latent component from
-3 S.D. to +3 S.D. (others held at the mean) on the reconstructed shape, for a
handful of components (the most active ones + the least active). This reproduces
that for our PointVAE.

Two adaptations to our setup:
  * Our model is ED -> predict-ES, so the encoder only ever sees ED. Decoding a
    latent code therefore yields a predicted-ES point cloud; each traversal cell
    shows how the predicted ES morphs as we move along one latent (ED-shape) mode.
    (Beetz autoencodes ED and ES separately and has two panels; we have one.)
  * "S.D." is the std of that component across the healthy population (= the
    aggregate posterior std = sqrt of the Beetz eq.6 activity). So low-activity
    dims move the shape little — the visual analog of the collapse story.

Rendering matches scripts/plot_crisp_run.py's beetz_style (same palette, view,
point sizes): LV purple / RV(+free wall) crimson / EPI translucent green shell.
Only the synthetic atlas is encoded (no patient data) -> safe to run directly.

Run from repo root (default = the beta0.1 z32 production latent model on T:):
  .venv\\Scripts\\python.exe scripts\\plot_latent_traversal_beetz.py
  .venv\\Scripts\\python.exe scripts\\plot_latent_traversal_beetz.py --ckpt <path> --n-top 5
"""
from __future__ import annotations

import argparse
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
ELEV, AZIM = 8, -88

# decoder-output index -> (name, colour, alpha, size), + the draw order that puts
# the translucent EPI shell down first (matches plot_crisp_run.SUBS_3 / SUBS_4).
STYLE_3 = {0: ("LV", "purple", 0.50, 5), 1: ("RV", "crimson", 0.45, 5),
           2: ("EPI", "forestgreen", 0.18, 4)}
ORDER_3 = [2, 0, 1]
STYLE_4 = {0: ("LV", "purple", 0.50, 5), 1: ("RV", "crimson", 0.45, 5),
           2: ("RVFW", "royalblue", 0.75, 7), 3: ("EPI", "forestgreen", 0.18, 4)}
ORDER_4 = [3, 0, 1, 2]


def load_model(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ck.get("config", {})
    m_per_sub = cfg.get("m_per_sub")
    m = tuple(m_per_sub) if m_per_sub else cfg.get("m", 256)
    merge = bool(cfg.get("merge_rvfw", False))
    ds0 = PointCloudDataset("data/", length=1, seed=0, merge_rvfw=merge)
    n_points = ds0[0][0].shape[-1]
    model = PointVAE(n_points=n_points, latent_dim=cfg.get("latent_dim", 32),
                     m=m, normalize=cfg.get("normalize_coords", False)).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, dict(epoch=ck.get("epoch"), merge=merge, beta=cfg.get("beta_max"),
                       latent_dim=cfg.get("latent_dim", 32),
                       tag=cfg.get("run_tag", "model"))


@torch.no_grad()
def encode_mu(model, merge, n, seed, bs):
    ds = PointCloudDataset("data/", length=n, seed=seed, merge_rvfw=merge)
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    return np.concatenate(
        [model(ed.to(DEVICE))[2].cpu().numpy() for ed, _ in loader], 0)


def as_list(dense):
    return ([dense[:, i] for i in range(dense.shape[1])]
            if torch.is_tensor(dense) else dense)


@torch.no_grad()
def decode(model, z):
    """z (B, D) -> list of per-substructure point clouds (B, P_i, 3), unit space."""
    _, dense = model.decoder(z.to(DEVICE))
    return as_list(dense)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=Path(
        "T:/ukb-shape-vae/checkpoints/2026-07-22_1149_chamfer_crisp_3label_b1/best.pt"))
    ap.add_argument("--n-samples", type=int, default=1000,
                    help="healthy encodings for the latent mean/std")
    ap.add_argument("--n-top", type=int, default=5,
                    help="most-active components to show; the least-active one is "
                         "always appended (Beetz's selection).")
    ap.add_argument("--sd", type=float, default=3.0, help="+/- how many SDs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/latent_activity/latent_traversal_beetz_style.png"))
    args = ap.parse_args()

    if not args.ckpt.is_file():
        print(f"missing checkpoint: {args.ckpt}  (remap T: or pass --ckpt)")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, info = load_model(args.ckpt)
    print(f"device={DEVICE}  {info['tag']}  z={info['latent_dim']}  "
          f"beta={info['beta']}  epoch={info['epoch']}")

    mu = encode_mu(model, info["merge"], args.n_samples, args.seed, 64)
    z_mean = mu.mean(0)
    z_sd = mu.std(0)
    activity = z_sd ** 2
    order = np.argsort(activity)[::-1]              # most active first
    # most-active n_top + the single least-active (dedup, keep order)
    chosen = list(order[:args.n_top]) + [order[-1]]
    seen, dims = set(), []
    for d in chosen:
        if d not in seen:
            seen.add(d); dims.append(int(d))
    offsets = [-args.sd, 0.0, args.sd]
    col_titles = [f"−{args.sd:g} SD", "Mean", f"+{args.sd:g} SD"]

    # Build every traversal code, decode in one batch.
    codes = []
    for d in dims:
        for off in offsets:
            z = z_mean.copy()
            z[d] = z_mean[d] + off * z_sd[d]
            codes.append(z)
    dense = decode(model, torch.tensor(np.stack(codes), dtype=torch.float32))
    n_sub = len(dense)
    style, draw = (STYLE_3, ORDER_3) if n_sub == 3 else (STYLE_4, ORDER_4)
    cells = [[dense[s][c].cpu().numpy() for s in range(n_sub)]
             for c in range(len(codes))]

    # shared cubic axis limits across every cell (honest morph comparison)
    allpts = np.concatenate([p for cell in cells for p in cell], 0)
    lo, hi = allpts.min(), allpts.max()
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    nrow = len(dims)
    fig = plt.figure(figsize=(3.7 * 3, 3.4 * nrow))
    for r, d in enumerate(dims):
        for c in range(3):
            cell = cells[r * 3 + c]
            ax = fig.add_subplot(nrow, 3, r * 3 + c + 1, projection="3d")
            for s in draw:
                name, col, a, sz = style[s]
                p = cell[s]
                ax.scatter(*p.T, s=sz, c=col, alpha=a, edgecolors="none",
                           label=name if (r == 0 and c == 0) else None)
            ax.view_init(elev=ELEV, azim=AZIM)
            ax.set_box_aspect((1, 1, 1))
            for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                lim(lo, hi)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(col_titles[c], fontsize=13, pad=0)
            if c == 0:
                rank = "least active" if d == int(order[-1]) else f"rank {list(order).index(d) + 1}"
                ax.text2D(-0.08, 0.5, f"dim {d}\n(act {activity[d]:.2f}, {rank})",
                          transform=ax.transAxes, rotation=90, va="center",
                          ha="center", fontsize=10)
    handles = [plt.Line2D([0], [0], marker="o", ls="", color=style[s][1],
                          label=style[s][0]) for s in range(n_sub)]
    fig.legend(handles=handles, loc="upper left", fontsize=9, markerscale=1.4)
    fig.suptitle(f"Latent traversal ±{args.sd:g} SD (Beetz 2022 Fig. 5 style) "
                 f"— {info['tag']} z={info['latent_dim']} β={info['beta']} "
                 f"(ep {info['epoch']})\neach cell = predicted ES; walking one "
                 f"latent ED-shape mode, others held at mean", fontsize=12)
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nshowed dims (top {args.n_top} + least): {dims}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
