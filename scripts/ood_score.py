"""Out-of-distribution (OOD) scoring of the MVD disease cohort against the healthy
3-label PointVAE (brief Tasks 4-6).

Two independent OOD channels, each served by the model trained for it (memory
current-status): the healthy model learns the normal ED->ES pseudo-motion, then we
ask how far each MVD patient falls outside that norm.

  (a) RECONSTRUCTION-ERROR OOD  (default model: chamfer_crisp_3label, beta=0.01).
      MVD ED -> model -> predicted "normative" ES; per-substructure Chamfer between
      the predicted ES and the ACTUAL MVD ES. A disease heart whose motion differs
      from the healthy norm reconstructs worse. We use the crisper (low-beta) model
      so the healthy residual floor is lowest -> best signal-to-noise for abnormal
      motion. Score = mean coverage RMS (mm), compared to a HEALTHY held-out
      reference distribution (so "OOD" means beyond healthy p95, not a raw mm value).

  (b) LATENT-SPACE OOD  (default model: chamfer_crisp_3label_b1, beta=0.1).
      Encode MVD ED -> mu (the ED shape's latent code); Mahalanobis distance to the
      healthy latent Gaussian (mu_h, Sigma_h fit on healthy ED encodings). We use the
      higher-beta model because its latent is regularized toward the prior (compact,
      prior-matched) so "far from healthy" is well defined; the low-beta latent is
      nearly an autoencoder's and its distances are far less meaningful. This is the
      analog of a PCA-mode deviation score.

Both models can be the SAME checkpoint (pass --latent-ckpt == --recon-ckpt) if you
prefer one model for both channels; the default is the principled split.

Outputs (into --out-dir):
  ood_scores.csv                 per-patient recon + latent scores and percentiles
  recon_ood_cohort.png           healthy box + each patient's recon error (strip)
  latent_ood_cohort.png          latent-PCA scatter + Mahalanobis strip
  patient_<id>.png               per patient: overlay | local-error heatmap | hist

Data access: this script READS datasets/VTK_MVD, so per memory vtk-mvd-access-
boundary the USER runs it. Validate the whole pipeline first with --self-test
(feeds healthy held-out samples as pseudo-patients; touches no VTK).

Run from repo root:
  .venv\\Scripts\\python.exe scripts\\ood_score.py --self-test
  .venv\\Scripts\\python.exe scripts\\ood_score.py --mvd-root datasets\\VTK_MVD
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
LABELS = [1.0, 2.0, 3.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "EPI"}
SUB_COLOUR = {1.0: "purple", 2.0: "crimson", 3.0: "forestgreen"}

DEFAULT_RECON = "T:/ukb-shape-vae/checkpoints/2026-07-22_1147_chamfer_crisp_3label/best.pt"
DEFAULT_LATENT = "T:/ukb-shape-vae/checkpoints/2026-07-22_1149_chamfer_crisp_3label_b1/best.pt"
ELEV, AZIM = 8, -88

# Patients dropped from the cohort analysis after manual triage (2026-07-22):
#   302 -> poor biv-me mesh fit (both channels artefactually extreme)
#   173 -> anatomical RV-outflow-tract (RVOT) outlier inflating RV/EPI, not a motion signal
#   203 -> exact duplicate of 202 (identical scores + alignment angle)
# Override with --exclude <ids...>, or --keep-all to score everyone.
DEFAULT_EXCLUDE = ("302", "173", "203")


# ---------------------------------------------------------------------------
# Model + tensor helpers
# ---------------------------------------------------------------------------

def load_model(ckpt_path: Path) -> tuple[PointVAE, dict]:
    """Load a crisp PointVAE from a checkpoint, reading arch from its config."""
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
    return model, dict(epoch=ck.get("epoch"), merge_rvfw=merge,
                       beta=cfg.get("beta_max"), latent_dim=cfg.get("latent_dim", 32))


def as_list(dense) -> list[torch.Tensor]:
    return ([dense[:, i] for i in range(dense.shape[1])]
            if torch.is_tensor(dense) else list(dense))


def sub_pts(t: torch.Tensor, label: float) -> torch.Tensor:
    """(3, N)+label -> (Q, 3) points of one substructure from a single (4, N) cloud."""
    return t[:3, t[3] == label].T


@torch.no_grad()
def predict_es(model: PointVAE, ed: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """ed (B, 4, N) -> (per-substructure predicted-ES list [(B, P_i, 3)], mu (B, D))."""
    _, dense, mu, _ = model(ed.to(DEVICE))
    return as_list(dense), mu


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def recon_error_one(pred_list: list[torch.Tensor], es: torch.Tensor) -> dict:
    """Per-substructure + pooled reconstruction error for one patient.

    Args:
        pred_list: predicted ES, one (1, P_i, 3) tensor per substructure (label i+1).
        es: actual ES cloud (4, N).

    Returns a dict with per-substructure coverage/precision RMS, the overall mean
    coverage/precision RMS (matching analyze_crisp_run conventions), and the pooled
    per-actual-point coverage distances with their coords (for the heatmap/hist).
    """
    per_sub, cov_sq, prec_sq = {}, [], []
    coords, cover = [], []
    for i, label in enumerate(LABELS):
        pred = pred_list[i][0].to(DEVICE)       # (P_i, 3)
        gt = sub_pts(es, label).to(DEVICE)      # (Q_i, 3)
        d2 = torch.cdist(gt, pred) ** 2
        cov = d2.min(1).values                  # (Q_i,) each GT pt -> nearest pred
        prec = d2.min(0).values                 # (P_i,) each pred pt -> nearest GT
        per_sub[NAMES[label]] = dict(
            cover_rms=cov.mean().sqrt().item(),
            prec_rms=prec.mean().sqrt().item(),
        )
        cov_sq.append(cov.mean().item())
        prec_sq.append(prec.mean().item())
        coords.append(gt.cpu().numpy())
        cover.append(cov.sqrt().cpu().numpy())
    return dict(
        per_sub=per_sub,
        cover_rms=float(np.sqrt(np.mean(cov_sq))),
        prec_rms=float(np.sqrt(np.mean(prec_sq))),
        coords=np.concatenate(coords),          # (N, 3) actual ES points
        cover=np.concatenate(cover),            # (N,) local error per actual ES point
    )


def mahalanobis(x: np.ndarray, mu_h: np.ndarray, cov_inv: np.ndarray) -> float:
    d = x - mu_h
    return float(np.sqrt(max(d @ cov_inv @ d, 0.0)))


def build_reference(recon_model, latent_model, n: int, seed: int, batch: int = 32) -> dict:
    """Healthy held-out reference: recon-error distribution + latent Gaussian/PCA.

    Runs both models over ``n`` fresh healthy atlas samples (merge_rvfw=True, a seed
    disjoint from training) and summarises what "in-distribution" looks like.
    """
    ds = PointCloudDataset("data/", length=n, seed=seed, merge_rvfw=True)
    loader = DataLoader(ds, batch_size=batch, shuffle=False)
    recon_scores, pooled_cover, mus = [], [], []
    sub_cover = {nm: [] for nm in NAMES.values()}  # per-substructure healthy floor
    rng = np.random.default_rng(0)
    for ed, es in loader:
        pred_b, _ = predict_es(recon_model, ed)
        _, mu_b = predict_es(latent_model, ed)
        mus.append(mu_b.cpu().numpy())
        for b in range(ed.shape[0]):
            r = recon_error_one([p[b:b + 1] for p in pred_b], es[b])
            recon_scores.append(r["cover_rms"])
            for nm in NAMES.values():
                sub_cover[nm].append(r["per_sub"][nm]["cover_rms"])
            # keep a random 200 per sample so the per-point band is light on memory
            sub = rng.choice(len(r["cover"]), min(200, len(r["cover"])), replace=False)
            pooled_cover.append(r["cover"][sub])
    mus = np.concatenate(mus)                    # (n, D)
    mu_h = mus.mean(0)
    cov = np.cov(mus.T)
    cov += np.eye(cov.shape[0]) * (np.trace(cov) / cov.shape[0]) * 1e-3  # ridge
    cov_inv = np.linalg.inv(cov)
    maha_h = np.array([mahalanobis(m, mu_h, cov_inv) for m in mus])
    # 2-D PCA of the healthy latent cloud (for the scatter)
    u, s, vt = np.linalg.svd(mus - mu_h, full_matrices=False)
    comps = vt[:2]                              # (2, D)
    healthy_2d = (mus - mu_h) @ comps.T         # (n, 2)
    return dict(
        recon_scores=np.array(recon_scores),
        recon_p95=float(np.percentile(recon_scores, 95)),
        pooled_cover=np.concatenate(pooled_cover),
        mu_h=mu_h, cov_inv=cov_inv, comps=comps, healthy_2d=healthy_2d,
        maha_h=maha_h, maha_p95=float(np.percentile(maha_h, 95)),
        # per-substructure healthy floor (median cover RMS) for the standardized score
        sub_floor={nm: float(np.median(sub_cover[nm])) for nm in NAMES.values()},
    )


def score_patient(ed, es, recon_model, latent_model, ref) -> dict:
    """Both OOD scores for one patient (ed, es are (4, N) tensors)."""
    pred_list, _ = predict_es(recon_model, ed[None])
    _, mu = predict_es(latent_model, ed[None])
    r = recon_error_one(pred_list, es)
    mu = mu[0].cpu().numpy()
    maha = mahalanobis(mu, ref["mu_h"], ref["cov_inv"])
    latent_2d = (mu - ref["mu_h"]) @ ref["comps"].T
    r.update(
        pred_list=[p[0].cpu().numpy() for p in pred_list],
        es=es[:3].T.cpu().numpy(),
        maha=maha,
        latent_2d=latent_2d,
        recon_pctile=float((ref["recon_scores"] < r["cover_rms"]).mean() * 100),
        latent_pctile=float((ref["maha_h"] < maha).mean() * 100),
        recon_ood=r["cover_rms"] > ref["recon_p95"],
        latent_ood=maha > ref["maha_p95"],
    )
    # per-substructure error as a multiple of the healthy floor (de-confounds RV
    # being intrinsically harder); the largest ratio = that patient's dominant region
    r["recon_ratio"] = {nm: r["per_sub"][nm]["cover_rms"] / ref["sub_floor"][nm]
                        for nm in NAMES.values()}
    r["dominant_sub"] = max(r["recon_ratio"], key=r["recon_ratio"].get)
    return r


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _3d(ax, lim: float = 55.0):
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect((1, 1, 1))
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-lim, lim)
    ax.set_axis_off()


def plot_patient(pid: str, r: dict, ref: dict, vmax: float, out: Path) -> None:
    """Per-patient figure: normative-vs-actual overlay | local-error heatmap | hist."""
    actual = r["es"]                                   # (N, 3) actual ES
    pred = np.concatenate(r["pred_list"])              # (P, 3) normative ES
    idx = np.random.default_rng(0).choice(len(pred), min(len(actual), len(pred)),
                                          replace=False)
    predc = pred[idx]
    # zoom each panel to the actual heart's extent (symmetric cube) so it fills the
    # frame instead of floating in a fixed ±55 mm box
    lim = float(np.abs(np.concatenate([actual, pred])).max()) * 1.05

    fig = plt.figure(figsize=(18, 5.2))

    # (1) overlay: normative (healthy-predicted) ES vs actual ES — small dots + alpha
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.computed_zorder = False
    ax.scatter(*actual.T, s=2, c="tab:blue", alpha=0.35, edgecolors="none",
               label="actual ES", zorder=1)
    ax.scatter(*predc.T, s=2, c="tab:orange", alpha=0.35, edgecolors="none",
               label="normative ES (healthy model)", zorder=2)
    ax.set_title(f"{pid}: normative vs actual ES")
    ax.legend(loc="upper left", fontsize=8, markerscale=3)
    _3d(ax, lim)

    # (2) local error heatmap: actual ES coloured by distance to nearest normative pt
    ax = fig.add_subplot(1, 3, 2, projection="3d")
    p = ax.scatter(*r["coords"].T, s=3, c=r["cover"], cmap="inferno",
                   vmin=0, vmax=vmax, edgecolors="none")
    ax.set_title(f"local recon error (mm)\nmean {r['cover'].mean():.2f}  "
                 f"p90 {np.percentile(r['cover'], 90):.2f}")
    _3d(ax, lim)
    fig.colorbar(p, ax=ax, shrink=0.6, label="mm")

    # (3) spread: per-point error, patient vs healthy reference band
    ax = fig.add_subplot(1, 3, 3)
    bins = np.linspace(0, vmax, 50)
    ax.hist(ref["pooled_cover"], bins=bins, density=True, color="tab:green",
            alpha=0.4, label="healthy ref")
    ax.hist(r["cover"], bins=bins, density=True, histtype="step", color="tab:red",
            lw=1.8, label=pid)
    ax.axvline(np.median(r["cover"]), color="tab:red", ls="--", lw=1)
    ax.axvline(np.median(ref["pooled_cover"]), color="tab:green", ls="--", lw=1)
    ax.set_xlabel("local error (mm)")
    ax.set_ylabel("density")
    ax.set_title("error spread vs healthy")
    ax.legend(fontsize=8)

    ood = ("recon " + ("OOD" if r["recon_ood"] else "in-dist") + "  |  latent " +
           ("OOD" if r["latent_ood"] else "in-dist"))
    fig.suptitle(f"{pid}   recon RMS {r['cover_rms']:.2f} mm "
                 f"(p{r['recon_pctile']:.0f})   Mahalanobis {r['maha']:.1f} "
                 f"(p{r['latent_pctile']:.0f})   [{ood}]", fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot_recon_cohort(scored: list[dict], ref: dict, out: Path) -> None:
    """Healthy recon-error box + each patient as a dot (absolute-error spread)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(ref["recon_scores"], vert=True, positions=[0], widths=0.5,
               patch_artist=True, boxprops=dict(facecolor="tab:green", alpha=0.35),
               medianprops=dict(color="k"), showfliers=False)
    ax.axhline(ref["recon_p95"], color="tab:green", ls="--",
               label=f"healthy p95 = {ref['recon_p95']:.2f} mm")
    x = np.random.default_rng(1).normal(1.0, 0.04, len(scored))
    y = [s["cover_rms"] for s in scored]
    colours = ["tab:red" if s["recon_ood"] else "tab:blue" for s in scored]
    ax.scatter(x, y, c=colours, s=60, zorder=3, edgecolors="k", linewidths=0.5)
    for xi, s in zip(x, scored):
        ax.annotate(s["patient"], (xi, s["cover_rms"]), fontsize=7,
                    xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["healthy\nheld-out", "MVD\npatients"])
    ax.set_ylabel("reconstruction error — mean coverage RMS (mm)")
    ax.set_title("Reconstruction-error OOD (red = beyond healthy p95)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot_latent_cohort(scored: list[dict], ref: dict, out: Path) -> None:
    """Latent-PCA scatter (healthy cloud + patients) | Mahalanobis strip."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    # left: 2-D PCA of the healthy latent cloud with patients overlaid
    ax1.scatter(*ref["healthy_2d"].T, s=8, c="tab:green", alpha=0.25,
                edgecolors="none", label="healthy")
    for s in scored:
        c = "tab:red" if s["latent_ood"] else "tab:blue"
        ax1.scatter(*s["latent_2d"], s=70, c=c, edgecolors="k", linewidths=0.6, zorder=3)
        ax1.annotate(s["patient"], s["latent_2d"], fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    ax1.set_xlabel("latent PC1")
    ax1.set_ylabel("latent PC2")
    ax1.set_title("Latent space (PCA of healthy encodings)\nred = OOD patient")
    ax1.legend(loc="upper right", fontsize=8)

    # right: Mahalanobis distance — healthy box + patient dots + threshold
    ax2.boxplot(ref["maha_h"], vert=True, positions=[0], widths=0.5,
                patch_artist=True, boxprops=dict(facecolor="tab:green", alpha=0.35),
                medianprops=dict(color="k"), showfliers=False)
    ax2.axhline(ref["maha_p95"], color="tab:green", ls="--",
                label=f"healthy p95 = {ref['maha_p95']:.1f}")
    x = np.random.default_rng(2).normal(1.0, 0.04, len(scored))
    colours = ["tab:red" if s["latent_ood"] else "tab:blue" for s in scored]
    ax2.scatter(x, [s["maha"] for s in scored], c=colours, s=60, zorder=3,
                edgecolors="k", linewidths=0.5)
    for xi, s in zip(x, scored):
        ax2.annotate(s["patient"], (xi, s["maha"]), fontsize=7,
                     xytext=(4, 0), textcoords="offset points", va="center")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["healthy\nheld-out", "MVD\npatients"])
    ax2.set_ylabel("Mahalanobis distance to healthy latent")
    ax2.set_title("Latent-space OOD")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def write_csv(scored: list[dict], out: Path) -> None:
    cols = ["patient", "recon_cover_rms", "recon_prec_rms", "recon_LV", "recon_RV",
            "recon_EPI", "recon_LV_x", "recon_RV_x", "recon_EPI_x", "dominant_sub",
            "recon_pctile", "recon_ood", "latent_maha", "latent_pctile", "latent_ood"]
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in scored:
            w.writerow([
                s["patient"], f"{s['cover_rms']:.3f}", f"{s['prec_rms']:.3f}",
                f"{s['per_sub']['LV']['cover_rms']:.3f}",
                f"{s['per_sub']['RV']['cover_rms']:.3f}",
                f"{s['per_sub']['EPI']['cover_rms']:.3f}",
                f"{s['recon_ratio']['LV']:.2f}", f"{s['recon_ratio']['RV']:.2f}",
                f"{s['recon_ratio']['EPI']:.2f}", s["dominant_sub"],
                f"{s['recon_pctile']:.1f}", int(s["recon_ood"]),
                f"{s['maha']:.2f}", f"{s['latent_pctile']:.1f}", int(s["latent_ood"]),
            ])
    print(f"saved {out}")


def plot_substructure_standardized(scored: list[dict], ref: dict, out: Path) -> None:
    """Per-substructure error ÷ healthy floor: heatmap (all regions) + LV-vs-RV
    phenotype scatter. De-confounds RV/EPI being intrinsically harder, so a value >1
    means genuinely-worse-than-healthy for that region."""
    subs = list(NAMES.values())  # LV, RV, EPI
    order = sorted(scored, key=lambda s: -s["cover_rms"])  # worst overall first
    M = np.array([[s["recon_ratio"][nm] for nm in subs] for s in order])
    labels = [s["patient"] for s in order]

    fig, (axh, axs) = plt.subplots(
        1, 2, figsize=(13, max(4.5, 0.42 * len(order) + 1.6)),
        gridspec_kw=dict(width_ratios=[1.0, 1.1]))

    vmax = max(2.5, float(np.ceil(M.max())))
    im = axh.imshow(M, aspect="auto", cmap="YlOrRd", vmin=1.0, vmax=vmax)
    axh.set_xticks(range(len(subs)))
    axh.set_xticklabels(subs)
    axh.set_yticks(range(len(order)))
    axh.set_yticklabels(labels, fontsize=8)
    for i in range(len(order)):
        j = int(np.argmax(M[i]))
        axh.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                    edgecolor="tab:blue", lw=2))
        for jj in range(len(subs)):
            axh.text(jj, i, f"{M[i, jj]:.1f}", ha="center", va="center", fontsize=7,
                     color="black" if M[i, jj] < 0.6 * vmax + 0.4 else "white")
    axh.set_title("recon error ÷ healthy floor  (×baseline)\nblue box = dominant region")
    fig.colorbar(im, ax=axh, shrink=0.7, label="× healthy floor")

    lv = np.array([s["recon_ratio"]["LV"] for s in scored])
    rv = np.array([s["recon_ratio"]["RV"] for s in scored])
    epi = np.array([s["recon_ratio"]["EPI"] for s in scored])
    sc = axs.scatter(lv, rv, c=epi, cmap="viridis", s=70, edgecolors="k", linewidths=0.5)
    hi = max(lv.max(), rv.max()) * 1.1
    axs.plot([0, hi], [0, hi], "k--", lw=1, alpha=0.6)
    axs.text(0.97, 0.04, "below line = LV-dominant", transform=axs.transAxes,
             ha="right", fontsize=8, color="gray")
    axs.text(0.04, 0.96, "above line = RV-dominant", transform=axs.transAxes,
             ha="left", va="top", fontsize=8, color="gray")
    for s in scored:
        axs.annotate(s["patient"], (s["recon_ratio"]["LV"], s["recon_ratio"]["RV"]),
                     fontsize=7, xytext=(3, 3), textcoords="offset points")
    axs.set_xlabel("LV error ÷ healthy floor")
    axs.set_ylabel("RV error ÷ healthy floor")
    axs.set_xlim(0, hi)
    axs.set_ylim(0, hi)
    axs.set_aspect("equal")
    axs.set_title("Motion phenotype")
    fig.colorbar(sc, ax=axs, shrink=0.7, label="EPI ÷ floor")

    fig.suptitle("Per-substructure standardised reconstruction error", fontsize=13)
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


# ---------------------------------------------------------------------------
# Patient iterators (real VTK cohort, or healthy pseudo-patients for --self-test)
# ---------------------------------------------------------------------------

def iter_mvd(root: str):
    from datasets.mvd_dataset import ATLAS_COUNTS, load_patient, patient_dirs
    dirs = patient_dirs(root)
    if not dirs:
        raise SystemExit(f"no patient folders with *.vtk under {root}")
    print(f"found {len(dirs)} patient folder(s) under {root}")
    for pd in dirs:
        try:
            ed, es, meta = load_patient(pd, target_counts=ATLAS_COUNTS, align=True)
        except Exception as e:  # noqa: BLE001 - one bad patient shouldn't abort the run
            print(f"  !! skipping {pd.name}: {type(e).__name__}: {e}")
            continue
        yield ed, es, meta["patient"]


def iter_selftest(n: int, seed: int):
    """Healthy held-out samples posing as patients — validates the pipeline and
    should score IN-distribution (low error, near the healthy latent cloud)."""
    ds = PointCloudDataset("data/", length=n, seed=seed, merge_rvfw=True)
    for i in range(n):
        ed, es = ds[i]
        yield ed, es, f"healthy_{i:02d}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mvd-root", default="datasets/VTK_MVD",
                    help="cohort folder of patient sub-dirs of *.vtk (default)")
    ap.add_argument("--recon-ckpt", default=DEFAULT_RECON,
                    help="model for reconstruction-error OOD (default: beta=0.01)")
    ap.add_argument("--latent-ckpt", default=DEFAULT_LATENT,
                    help="model for latent-space OOD (default: beta=0.1). Pass the "
                         "same path as --recon-ckpt to use one model for both.")
    ap.add_argument("--out-dir", default="checkpoints/ood_results")
    ap.add_argument("--n-healthy", type=int, default=1024,
                    help="held-out healthy samples for the reference distribution")
    ap.add_argument("--ref-seed", type=int, default=20260722)
    ap.add_argument("--self-test", action="store_true",
                    help="score healthy held-out samples as pseudo-patients (no VTK)")
    ap.add_argument("--self-test-n", type=int, default=10)
    ap.add_argument("--exclude", nargs="*", default=None,
                    help=f"patient ids to drop (default triage: {DEFAULT_EXCLUDE})")
    ap.add_argument("--keep-all", action="store_true",
                    help="score every patient (ignore the default exclude list)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={DEVICE}\nrecon={args.recon_ckpt}\nlatent={args.latent_ckpt}\n"
          f"out_dir={out_dir}\n")

    recon_model, ri = load_model(Path(args.recon_ckpt))
    latent_model, li = load_model(Path(args.latent_ckpt))
    print(f"recon  model: epoch {ri['epoch']}  beta {ri['beta']}  "
          f"merge_rvfw {ri['merge_rvfw']}")
    print(f"latent model: epoch {li['epoch']}  beta {li['beta']}  "
          f"latent_dim {li['latent_dim']}\n")
    if not (ri["merge_rvfw"] and li["merge_rvfw"]):
        raise SystemExit("both checkpoints must be 3-label (merge_rvfw=True) models.")

    print(f"building healthy reference from {args.n_healthy} held-out samples ...")
    ref = build_reference(recon_model, latent_model, args.n_healthy, args.ref_seed)
    print(f"  healthy recon RMS: median {np.median(ref['recon_scores']):.2f}  "
          f"p95 {ref['recon_p95']:.2f} mm")
    print("  healthy per-substructure floor (median cover RMS): "
          + ", ".join(f"{nm} {ref['sub_floor'][nm]:.2f}" for nm in NAMES.values())
          + " mm")
    print(f"  healthy Mahalanobis: median {np.median(ref['maha_h']):.1f}  "
          f"p95 {ref['maha_p95']:.1f}\n")

    exclude = (set() if args.keep_all
               else set(args.exclude if args.exclude is not None else DEFAULT_EXCLUDE))
    if exclude:
        print(f"excluding {sorted(exclude)} (triage; --keep-all to include)\n")

    src = (iter_selftest(args.self_test_n, args.ref_seed + 1) if args.self_test
           else iter_mvd(args.mvd_root))

    vmax = float(np.percentile(ref["pooled_cover"], 99))  # shared heatmap scale
    scored = []
    for ed, es, pid in src:
        if pid in exclude:
            print(f"  {pid:>12s}  excluded (triage)")
            continue
        s = score_patient(ed, es, recon_model, latent_model, ref)
        s["patient"] = pid
        scored.append(s)
        plot_patient(pid, s, ref, vmax, out_dir / f"patient_{pid}.png")
        print(f"  {pid:>12s}  recon {s['cover_rms']:.2f}mm (p{s['recon_pctile']:.0f}"
              f"{' OOD' if s['recon_ood'] else ''})  maha {s['maha']:.1f} "
              f"(p{s['latent_pctile']:.0f}{' OOD' if s['latent_ood'] else ''})")

    if not scored:
        raise SystemExit(f"no patients found under {args.mvd_root}")

    plot_recon_cohort(scored, ref, out_dir / "recon_ood_cohort.png")
    plot_latent_cohort(scored, ref, out_dir / "latent_ood_cohort.png")
    plot_substructure_standardized(scored, ref,
                                   out_dir / "recon_substructure_standardized.png")
    write_csv(scored, out_dir / "ood_scores.csv")
    n_r = sum(s["recon_ood"] for s in scored)
    n_l = sum(s["latent_ood"] for s in scored)
    print(f"\n{len(scored)} scored — recon-OOD {n_r}, latent-OOD {n_l} "
          f"(healthy p95 thresholds).")


if __name__ == "__main__":
    main()
