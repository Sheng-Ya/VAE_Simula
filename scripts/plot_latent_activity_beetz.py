"""Beetz-2022 Figure-4-style latent-activity plot for the latent-dim sweep.

Reproduces the look of Beetz et al. 2022 (`beets_2022_vae.pdf`) Fig. 4: the
activity of each latent dimension expressed as a PERCENTAGE of the total activity,
with dimensions sorted in decreasing order (blue bars, linear axis). Here it is
applied to our beta=0.1 3-label models at latent_dim 32 / 48 / 64.

Beetz's Fig. 4 has two panels, activity "for End-Diastole" (A) and "for
End-Systole" (B). Our model is ED -> predict-ES, so the encoder only ever sees the
ED cloud; there is no ES-activity analog (cf. memory latent-activity). So each
panel here is one latent size, all "for End-Diastole", and the comparison across
panels is z32 vs z48 vs z64 instead of ED vs ES.

The activity metric A_u = Var_x(mu_u) is exactly the one in scripts/latent_activity.py
(Beetz eq. 6 / Burda 2016), reused here; this script just renders it Beetz-style.
Only the synthetic atlas is encoded (no patient data) -> safe to run directly.

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\plot_latent_activity_beetz.py            # z32/z48/z64 on T:
  .venv\\Scripts\\python.exe scripts\\plot_latent_activity_beetz.py --ckpt <path> ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.latent_activity import (  # noqa: E402
    activity_stats, encode_healthy, load_model,
)

# The three beta=0.1 latent-sweep models on the T: mount (z32 = production _b1).
DEFAULT_CKPTS = [
    "T:/ukb-shape-vae/checkpoints/2026-07-22_1149_chamfer_crisp_3label_b1/best.pt",
    "T:/ukb-shape-vae/checkpoints/2026-08-07_1849_chamfer_crisp_3label_b1_z48/best.pt",
    "T:/ukb-shape-vae/checkpoints/2026-08-07_1850_chamfer_crisp_3label_b1_z64/best.pt",
]
BAR_BLUE = "#3d6fb4"  # ~ Beetz Fig. 4 bar colour


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=None,
                    help="checkpoint(s); repeat. Default: z32/z48/z64 on T:.")
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=1e-2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/latent_activity/latent_activity_beetz_style.png"))
    args = ap.parse_args()

    ckpts = [Path(c) for c in (args.ckpt or DEFAULT_CKPTS)]
    ckpts = [c for c in ckpts if c.is_file()]
    if not ckpts:
        print("No checkpoints found — pass --ckpt or remap the T: mount.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)

    panels = []
    for cp in ckpts:
        model, info = load_model(cp)
        mu, logvar = encode_healthy(model, info["merge_rvfw"], args.n_samples,
                                    args.seed, args.batch_size)
        s = activity_stats(mu, logvar, args.threshold)
        pct = 100.0 * s["activity"][s["order"]] / s["activity"].sum()
        panels.append((info, s, pct))
        print(f"z={info['latent_dim']:>2}  eff-dim(90%)={s['d90']:>2}  "
              f"PR={s['pr']:.1f}  top={pct[0]:.1f}%  min={pct[-1]:.2f}%")

    ymax = max(p[2][0] for p in panels) * 1.12
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (info, s, pct) in zip(axes, panels):
        D = pct.size
        x = np.arange(1, D + 1)
        ax.bar(x, pct, color=BAR_BLUE, width=0.85)
        # uniform reference: if every dim were equally active -> 100/D %
        ax.axhline(100.0 / D, ls="--", lw=1.0, color="gray", alpha=0.8,
                   label=f"uniform ({100.0 / D:.1f}%)")
        ax.set_title(f"latent dim = {D}   (β={info['beta']})\n"
                     f"eff. dim {s['d90']} (90% var),  participation {s['pr']:.0f}",
                     fontsize=10)
        ax.set_xlabel("Latent space dimension (sorted)")
        ax.set_xlim(0.4, D + 0.6)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.legend(fontsize=8, loc="upper right", frameon=False)
    axes[0].set_ylabel("Percentage of total activity (%)")
    axes[0].set_ylim(0, ymax)
    fig.suptitle("Latent activity per dimension  (Beetz 2022 Fig. 4 style, "
                 "End-Diastole)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
