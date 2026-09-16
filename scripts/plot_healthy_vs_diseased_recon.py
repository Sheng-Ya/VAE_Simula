"""2x2 healthy-vs-diseased reconstruction figure with a per-point error overlay.

Four hearts, all reconstructed by the SAME healthy 3-label PointVAE (ED -> predict
normative ES):

    row 0  HEALTHY atlas heart   | ED input (GT)  | ES: GT(grey) + prediction coloured by error
    row 1  DISEASED patient 204  | ED input (GT)  | ES: GT(grey) + prediction coloured by error

Left column = the model's ED *input* (Beetz substructure palette: LV purple /
RV+free-wall crimson / EPI green shell), i.e. panel 1 of plot_crisp_run's
``beetz_style.png``.

Right column = panel 4 of ``beetz_style.png`` (GT grey vs prediction) but with the
prediction points recoloured by their **reconstruction error to the GT** — each
predicted-ES point is coloured by the distance to the nearest actual-ES point of the
same substructure (mm). Both right panels share one colour scale, so the diseased
heart — fed through the *healthy* model — lights up hotter where its ED->ES motion
departs from the normal pattern the model learned. This is the visual twin of the
recon-error OOD channel in ``ood_score.py``.

Data access: the diseased row READS datasets/VTK_MVD, so per memory
vtk-mvd-access-boundary the USER runs it. Validate rendering first with --self-test
(the bottom row uses a second healthy held-out sample as a stand-in; touches no VTK).

Run from repo root (on the machine where the checkpoint + VTK live):
  .venv\\Scripts\\python.exe scripts\\plot_healthy_vs_diseased_recon.py --self-test \\
      --recon-ckpt checkpoints\\2026-07-21_1720_dwc_finetune\\best.pt
  .venv\\Scripts\\python.exe scripts\\plot_healthy_vs_diseased_recon.py --patient 204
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from models import PointVAE  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ELEV, AZIM = 8, -88
ERR_CMAP = "inferno_r"  # inferno flipped: yellow = low error, dark = high (override --err-cmap)

DEFAULT_RECON = "T:/ukb-shape-vae/checkpoints/2026-07-22_1147_chamfer_crisp_3label/best.pt"

# ED-input substructure palette (Beetz Fig. 3A). Two schemes; scheme() picks by the
# checkpoint's merge_rvfw. (label, name, colour, alpha, size); EPI shell drawn first.
SUBS_4 = [(4.0, "EPI", "forestgreen", 0.16, 4), (1.0, "LV", "purple", 0.50, 5),
          (2.0, "RV", "crimson", 0.45, 5), (3.0, "RVFW", "royalblue", 0.75, 7)]
SUBS_3 = [(3.0, "EPI", "forestgreen", 0.16, 4), (1.0, "LV", "purple", 0.50, 5),
          (2.0, "RV", "crimson", 0.45, 5)]


def scheme(merge_rvfw: bool):
    """(SUBS palette, decoder-order labels) for the 3- or 4-label model."""
    return (SUBS_3, [1.0, 2.0, 3.0]) if merge_rvfw else (SUBS_4, [1.0, 2.0, 3.0, 4.0])


def as_list(dense):
    return ([dense[:, i] for i in range(dense.shape[1])]
            if torch.is_tensor(dense) else list(dense))


def sub_pts(t: torch.Tensor, label: float) -> np.ndarray:
    """(4, N) cloud -> (Q, 3) points of one substructure."""
    return t[:3, t[3] == label].T.cpu().numpy()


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
    return model, merge, ck.get("epoch"), cfg.get("run_tag", "model")


@torch.no_grad()
def reconstruct(model, ed: torch.Tensor):
    """(4, N) ED -> list of per-substructure predicted-ES clouds [(P_i, 3)]."""
    _, dense, _, _ = model(ed[None].to(DEVICE))
    return [p[0].cpu() for p in as_list(dense)]


def prediction_error(pred_list, es: torch.Tensor, labels):
    """Per predicted-ES point, distance (mm) to the nearest actual-ES point of the
    SAME substructure. Returns (coords (P,3), err (P,)) pooled over substructures."""
    coords, err = [], []
    for i, l in enumerate(labels):
        pred = pred_list[i]                                   # (P_i, 3)
        gt = torch.from_numpy(sub_pts(es, l)).float()         # (Q_i, 3)
        d = torch.cdist(pred, gt).min(1).values               # (P_i,) -> nearest GT
        coords.append(pred.numpy())
        err.append(d.numpy())
    return np.concatenate(coords), np.concatenate(err)


def draw_ed(ax, ed: torch.Tensor, subs, lim, legend=False):
    """ED input point cloud, coloured by substructure."""
    for l, name, c, a, s in subs:
        ax.scatter(*sub_pts(ed, l).T, s=s, c=c, alpha=a, edgecolors="none",
                   label=name if legend else None)
    _axes3d(ax, lim)
    if legend:
        ax.legend(loc="upper left", fontsize=8, markerscale=2)


def draw_overlay(ax, es: torch.Tensor, coords, err, lim, vmax,
                 pred_size, gt_size, gt_color, gt_alpha, cmap):
    """GT ES (grey backdrop) with the prediction points coloured by error to GT."""
    gt = es[:3].T.cpu().numpy()
    ax.computed_zorder = False
    ax.scatter(*gt.T, s=gt_size, c=gt_color, alpha=gt_alpha, edgecolors="none", zorder=1)
    p = ax.scatter(*coords.T, s=pred_size, c=err, cmap=cmap, vmin=0, vmax=vmax,
                   edgecolors="none", zorder=2)
    _axes3d(ax, lim)
    return p


def _axes3d(ax, lim):
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_box_aspect((1, 1, 1))
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-lim, lim)
    ax.set_axis_off()


def get_healthy(seed, length, sample, merge):
    ds = PointCloudDataset("data/", length=length, seed=seed, merge_rvfw=merge)
    return ds[sample]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recon-ckpt", default=DEFAULT_RECON,
                    help="healthy 3-label PointVAE (default: chamfer_crisp_3label b0.01)")
    ap.add_argument("--mvd-root", default="datasets/VTK_MVD")
    ap.add_argument("--patient", default="204", help="diseased patient id (folder name)")
    ap.add_argument("--healthy-seed", type=int, default=42)
    ap.add_argument("--healthy-length", type=int, default=384)
    ap.add_argument("--healthy-sample", type=int, default=0)
    ap.add_argument("--self-test", action="store_true",
                    help="bottom row uses a 2nd healthy sample instead of the VTK patient")
    ap.add_argument("--err-vmax", type=float, default=None,
                    help="fixed error colour-scale max (mm); default = 97th pct of both")
    ap.add_argument("--pred-size", type=float, default=3.0,
                    help="prediction (reconstruction) point size")
    ap.add_argument("--gt-size", type=float, default=4.0, help="GT backdrop point size")
    ap.add_argument("--gt-color", default="dimgray", help="GT backdrop colour")
    ap.add_argument("--gt-alpha", type=float, default=0.45, help="GT backdrop opacity")
    ap.add_argument("--err-cmap", default=ERR_CMAP,
                    help="error colormap (default inferno_r: yellow=low, dark=high)")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--white-bg", action="store_true",
                    help="opaque white background (default: transparent)")
    ap.add_argument("--no-singles", action="store_true",
                    help="skip the per-heart standalone PNGs (default: also write them)")
    ap.add_argument("--singles-dir", type=Path, default=None,
                    help="folder for the per-heart PNGs (default: <out>_hearts/)")
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/ood_results/healthy_vs_diseased_recon.png"))
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, merge, epoch, tag = load_model(Path(args.recon_ckpt))
    subs, labels = scheme(merge)
    print(f"device={DEVICE}  ckpt={tag} (epoch {epoch})  merge_rvfw={merge}")

    # --- top row: a healthy atlas heart --------------------------------------
    ed_h, es_h = get_healthy(args.healthy_seed, args.healthy_length,
                             args.healthy_sample, merge)
    pred_h = reconstruct(model, ed_h)
    coords_h, err_h = prediction_error(pred_h, es_h, labels)

    # --- bottom row: diseased patient (or a 2nd healthy stand-in for --self-test)
    if args.self_test:
        if not merge:
            print("note: 4-label checkpoint -> self-test bottom row is also 4-label")
        ed_d, es_d = get_healthy(args.healthy_seed + 1, args.healthy_length,
                                 args.healthy_sample, merge)
        bottom_label = "healthy stand-in (self-test)"
        bottom_slug = "healthy_standin"
    else:
        if not merge:
            raise SystemExit("scoring a real patient needs the 3-label (merge_rvfw) model.")
        from datasets.mvd_dataset import ATLAS_COUNTS, load_patient
        pdir = Path(args.mvd_root) / args.patient
        if not pdir.is_dir():
            raise SystemExit(f"no patient folder: {pdir}")
        ed_d, es_d, meta = load_patient(pdir, target_counts=ATLAS_COUNTS, align=True)
        print(f"patient {meta['patient']}: ES frame {meta['es_frame']}, "
              f"align {meta['align_angle']} deg, counts {meta['counts']}")
        bottom_label = f"MVD patient {args.patient}"
        bottom_slug = f"patient{args.patient}"
    pred_d = reconstruct(model, ed_d)
    coords_d, err_d = prediction_error(pred_d, es_d, labels)

    # --- shared scales -------------------------------------------------------
    allpts = np.concatenate([sub_pts(ed_h, l) for l, *_ in subs]
                            + [sub_pts(ed_d, l) for l, *_ in subs]
                            + [coords_h, coords_d, es_h[:3].T.numpy(), es_d[:3].T.numpy()])
    lim = float(np.abs(allpts).max()) * 1.05
    vmax = (args.err_vmax if args.err_vmax is not None
            else float(np.percentile(np.concatenate([err_h, err_d]), 97)))

    # --- render 2x2 ----------------------------------------------------------
    fig = plt.figure(figsize=(11, 10))
    rows = [("healthy", "healthy atlas heart", ed_h, es_h, coords_h, err_h),
            (bottom_slug, bottom_label, ed_d, es_d, coords_d, err_d)]
    mappable = None
    for r, (slug, name, ed, es, coords, err) in enumerate(rows):
        ax_ed = fig.add_subplot(2, 2, r * 2 + 1, projection="3d")
        draw_ed(ax_ed, ed, subs, lim, legend=(r == 0))
        ax_ed.set_title(f"{name}\nED input (GT)", fontsize=11)

        ax_ov = fig.add_subplot(2, 2, r * 2 + 2, projection="3d")
        mappable = draw_overlay(ax_ov, es, coords, err, lim, vmax,
                                args.pred_size, args.gt_size, args.gt_color,
                                args.gt_alpha, args.err_cmap)
        ax_ov.set_title(f"ES: GT (grey) vs prediction (error-coloured)\n"
                        f"mean {err.mean():.2f} mm   p90 {np.percentile(err, 90):.2f} mm",
                        fontsize=11)

    cbar = fig.colorbar(mappable, ax=fig.axes, shrink=0.55, pad=0.02,
                        location="right")
    cbar.set_label("prediction error to GT (mm)")
    fig.suptitle("Healthy VAE reconstruction: healthy vs diseased ED->ES motion\n"
                 "prediction points coloured by distance to the actual ES "
                 "(shared scale) — the diseased heart deviates more", fontsize=13)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", transparent=not args.white_bg)
    plt.close(fig)
    print(f"wrote {args.out}")

    # --- per-heart standalone PNGs (bare heart, high-res, transparent) --------
    if not args.no_singles:
        sdir = args.singles_dir or args.out.with_name(args.out.stem + "_hearts")
        sdir.mkdir(parents=True, exist_ok=True)
        transp = not args.white_bg
        for slug, _name, ed, es, coords, err in rows:
            f = plt.figure(figsize=(7, 7))
            a = f.add_subplot(111, projection="3d")
            draw_ed(a, ed, subs, lim, legend=False)
            f.savefig(sdir / f"{slug}_ed.png", dpi=args.dpi, bbox_inches="tight",
                      pad_inches=0, transparent=transp)
            plt.close(f)

            f = plt.figure(figsize=(7, 7))
            a = f.add_subplot(111, projection="3d")
            draw_overlay(a, es, coords, err, lim, vmax, args.pred_size, args.gt_size,
                         args.gt_color, args.gt_alpha, args.err_cmap)
            f.savefig(sdir / f"{slug}_es.png", dpi=args.dpi, bbox_inches="tight",
                      pad_inches=0, transparent=transp)
            plt.close(f)
        print(f"wrote 4 per-heart PNGs -> {sdir}")
    print(f"error vmax (97th pct) = {vmax:.2f} mm")
    print(f"  healthy  mean {err_h.mean():.2f}  p90 {np.percentile(err_h, 90):.2f} mm")
    print(f"  {bottom_label:22s} mean {err_d.mean():.2f}  p90 {np.percentile(err_d, 90):.2f} mm")


if __name__ == "__main__":
    main()
