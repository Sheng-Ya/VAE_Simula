"""Latent-dimension activity ("active units") of a trained PointVAE.

This is the Beetz-2022 analysis (their eq. 6, the Burda et al. 2016 metric): how
many of the ``latent_dim`` dimensions actually encode shape, versus how many have
collapsed back onto the N(0, I) prior and carry no information. The metric is

    A_u = Cov_x( E_{q(z_u | x)}[z_u] )

i.e. for each latent unit ``u``, the VARIANCE across the (healthy) dataset of the
encoder posterior MEAN mu_u(x). A unit is "active" if A_u exceeds a small
threshold (Burda/Beetz use 1e-2); collapsed units sit near zero (mu ~ 0, posterior
std ~ 1 for every input). Counting the active units gives the model's EFFECTIVE
latent dimensionality.

Because our encoder input is always the ED cloud (ED -> predict ES), this measures
activity "for ED" in Beetz's sense: how many latent directions vary as ED shape
varies across the population — and, since the decoder is deterministic given z,
those are exactly the directions that channel ED variation into the ES prediction.

Interpretation caveat (memory current-status): the beta=0.01 model has KL almost
off (near-autoencoder), so it has little pressure to collapse unused units and will
tend to show most dims active; the beta=0.1 model is the regularized one where
collapse — and Beetz's clean "11 of 16" story — actually shows up. Run BOTH and
compare (that gap is what KL regularization buys you).

Only the SYNTHETIC atlas (data/UKBRVLV.h5) is encoded here — no patient data — so
this script is safe to run directly (unlike ood_score.py, cf. memory
vtk-mvd-access-boundary).

Run from repo root, e.g.:
  .venv\\Scripts\\python.exe scripts\\latent_activity.py          # default: T: production pair
  .venv\\Scripts\\python.exe scripts\\latent_activity.py --ckpt checkpoints\\<run>\\best.pt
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
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from models import PointVAE  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The two production 3-label models (same paths as ood_score); the no-arg default
# gives the beta0.01-vs-beta0.1 comparison once the T: mount is remapped.
DEFAULT_CKPTS = [
    "T:/ukb-shape-vae/checkpoints/2026-07-22_1147_chamfer_crisp_3label/best.pt",
    "T:/ukb-shape-vae/checkpoints/2026-07-22_1149_chamfer_crisp_3label_b1/best.pt",
]


# ---------------------------------------------------------------------------
# Model loading + encoding
# ---------------------------------------------------------------------------

def load_model(ckpt_path: Path) -> tuple[PointVAE, dict]:
    """Load a PointVAE from a checkpoint, reading its architecture from the config."""
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg = ck.get("config", {})
    m_per_sub = cfg.get("m_per_sub")
    m = tuple(m_per_sub) if m_per_sub else cfg.get("m", 256)
    merge = bool(cfg.get("merge_rvfw", False))
    ds0 = PointCloudDataset("data/", length=1, seed=0, merge_rvfw=merge)
    n_points = ds0[0][0].shape[-1]
    model = PointVAE(
        n_points=n_points, latent_dim=cfg.get("latent_dim", 32),
        m=m, normalize=cfg.get("normalize_coords", False),
    ).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, dict(
        epoch=ck.get("epoch"), merge_rvfw=merge, beta=cfg.get("beta_max"),
        latent_dim=cfg.get("latent_dim", 32), recon=cfg.get("recon_loss"),
    )


@torch.no_grad()
def encode_healthy(
    model: PointVAE, merge: bool, n_samples: int, seed: int, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode ``n_samples`` synthetic healthy ED clouds -> (mu, logvar) arrays (N, D).

    Routes through ``model(ed)`` (NOT ``model.encoder`` directly) so the crisp
    models' input normalization is applied; in ``eval`` mode the reparameterization
    returns mu, so the latent code is deterministic.
    """
    ds = PointCloudDataset("data/", length=n_samples, seed=seed, merge_rvfw=merge)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    mus, logvars = [], []
    for ed, _ in loader:
        _, _, mu, logvar = model(ed.to(DEVICE))
        mus.append(mu.cpu().numpy())
        logvars.append(logvar.cpu().numpy())
    return np.concatenate(mus, 0), np.concatenate(logvars, 0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def activity_stats(mu: np.ndarray, logvar: np.ndarray, threshold: float) -> dict:
    """Per-dimension activity (Beetz eq. 6) + KL cross-check, from (N, D) encodings."""
    activity = mu.var(axis=0)                       # A_u = Var_x(E[z_u|x])
    mean_mu = mu.mean(axis=0)                        # ~0 for collapsed dims
    post_std = np.exp(0.5 * logvar).mean(axis=0)     # ~1 for collapsed dims
    # Per-dim KL to N(0,1), averaged over the batch (matches models/loss.kl_divergence
    # without the sum over dims): -0.5 (1 + logvar - mu^2 - e^logvar).
    kl_dim = (-0.5 * (1.0 + logvar - mu ** 2 - np.exp(logvar))).mean(axis=0)
    active = activity > threshold
    order = np.argsort(activity)[::-1]               # dims, most-active first
    # Threshold-free effective dimensionality: how many dims hold 90% of the total
    # activity variance, and the participation ratio (sum^2 / sum-of-squares).
    total_var = float(activity.sum())
    if total_var > 0:
        cum = np.cumsum(activity[order]) / total_var
        d90 = int(np.searchsorted(cum, 0.90)) + 1
        pr = total_var ** 2 / float((activity ** 2).sum())
    else:
        d90, pr = 0, 0.0
    return dict(
        activity=activity, mean_mu=mean_mu, post_std=post_std, kl_dim=kl_dim,
        active=active, order=order, n_active=int(active.sum()),
        total_kl=float(kl_dim.sum()), d90=d90, pr=pr,
    )


def report(tag: str, info: dict, s: dict, threshold: float) -> None:
    """Print the per-dimension table + summary for one checkpoint."""
    D = s["activity"].size
    print(f"\n=== {tag} ===")
    print(f"  epoch={info['epoch']}  latent_dim={D}  beta={info['beta']}  "
          f"recon={info['recon']}  merge_rvfw={info['merge_rvfw']}")
    print(f"  ACTIVE UNITS: {s['n_active']} / {D}  (threshold {threshold:g})   "
          f"total KL={s['total_kl']:.1f} nats")
    print(f"  effective dims: {s['d90']} hold 90% of activity variance   "
          f"participation ratio={s['pr']:.1f}")
    print(f"  {'rank':>4} {'dim':>4} {'activity':>11} {'KL(nat)':>9} "
          f"{'post_std':>9}  active")
    for rank, d in enumerate(s["order"]):
        flag = "  *" if s["active"][d] else ""
        print(f"  {rank:>4d} {d:>4d} {s['activity'][d]:>11.4g} "
              f"{s['kl_dim'][d]:>9.3f} {s['post_std'][d]:>9.3f}{flag}")


# ---------------------------------------------------------------------------
# Plots + CSV
# ---------------------------------------------------------------------------

def plot_one(tag: str, s: dict, threshold: float, out_dir: Path) -> Path:
    """Sorted per-dim activity + KL bars for a single checkpoint."""
    act = np.maximum(s["activity"][s["order"]], 1e-8)  # log-safe
    kl = s["kl_dim"][s["order"]]
    x = np.arange(act.size)
    colours = ["tab:blue" if a > threshold else "lightgray" for a in act]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax0.bar(x, act, color=colours)
    ax0.axhline(threshold, color="crimson", ls="--", lw=1,
                label=f"threshold {threshold:g}")
    ax0.set_yscale("log")
    ax0.set_xlabel("latent dim (sorted by activity)")
    ax0.set_ylabel("activity  A_u = Var_x(mu_u)")
    ax0.set_title(f"{tag}\nactive units: {s['n_active']} / {act.size}")
    ax0.legend(fontsize=8)

    ax1.bar(x, kl, color=colours)
    ax1.set_xlabel("latent dim (same order)")
    ax1.set_ylabel("per-dim KL to N(0,1) [nats]")
    ax1.set_title(f"per-dimension KL  (total {s['total_kl']:.1f})")
    fig.tight_layout()
    out = out_dir / f"latent_activity_{tag}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_compare(results: list[tuple[str, dict, dict]], threshold: float,
                 out_dir: Path) -> Path:
    """Overlay sorted-activity curves for all checkpoints (the beta comparison)."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for tag, info, s in results:
        act = np.maximum(s["activity"][s["order"]], 1e-8)
        ax.plot(np.arange(act.size), act, marker="o", ms=3,
                label=f"{tag}  (beta={info['beta']}, active {s['n_active']}/{act.size})")
    ax.axhline(threshold, color="crimson", ls="--", lw=1, label=f"threshold {threshold:g}")
    ax.set_yscale("log")
    ax.set_xlabel("latent dim (sorted by activity, per model)")
    ax.set_ylabel("activity  A_u = Var_x(mu_u)")
    ax.set_title("Latent activity spectrum")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = out_dir / "latent_activity_compare.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def write_csv(results: list[tuple[str, dict, dict]], out_dir: Path) -> Path:
    """Per-dimension activity/KL for every checkpoint, long format."""
    out = out_dir / "latent_activity.csv"
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ckpt", "beta", "latent_dim", "n_active", "dim",
                    "activity", "kl_nats", "post_std", "active"])
        for tag, info, s in results:
            for d in range(s["activity"].size):
                w.writerow([tag, info["beta"], s["activity"].size, s["n_active"],
                            d, f"{s['activity'][d]:.6g}", f"{s['kl_dim'][d]:.6g}",
                            f"{s['post_std'][d]:.6g}", int(s["active"][d])])
    return out


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=None,
                    help="checkpoint path(s); repeat for several. Default: the two "
                         "production 3-label models on T:.")
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=1e-2,
                    help="active-unit cutoff on A_u (Burda/Beetz use 1e-2).")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/latent_activity"))
    args = ap.parse_args()

    ckpts = args.ckpt if args.ckpt else DEFAULT_CKPTS
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE}  n_samples={args.n_samples}  threshold={args.threshold:g}")

    results: list[tuple[str, dict, dict]] = []
    for cp in ckpts:
        cp = Path(cp)
        if not cp.is_file():
            print(f"!! missing checkpoint, skipping: {cp}")
            continue
        tag = cp.parent.name or cp.stem
        model, info = load_model(cp)
        mu, logvar = encode_healthy(model, info["merge_rvfw"], args.n_samples,
                                    args.seed, args.batch_size)
        s = activity_stats(mu, logvar, args.threshold)
        report(tag, info, s, args.threshold)
        plot_one(tag, s, args.threshold, args.out_dir)
        results.append((tag, info, s))

    if not results:
        print("\nNo checkpoints loaded — pass --ckpt or remap the T: mount.")
        return
    csv_path = write_csv(results, args.out_dir)
    cmp_path = plot_compare(results, args.threshold, args.out_dir) if len(results) > 1 else None
    print(f"\nwrote {csv_path}")
    if cmp_path:
        print(f"wrote {cmp_path}")
    print(f"per-checkpoint plots in {args.out_dir}/")


if __name__ == "__main__":
    main()
