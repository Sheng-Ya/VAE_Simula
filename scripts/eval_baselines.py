"""Compare trained PointVAE checkpoints against simple ED→ES baselines.

The training metric ``val_recon`` sums coarse + dense Chamfer distance (mm²)
over the substructures, so on its own it does not say whether the model is any
good. This script reports, on fresh synthetic hearts and in the same metric:

* ``vae_coarse`` / ``vae_dense`` — the model, decoding the latent mean.
* ``floor_coarse`` — a random subsample of the true ES with as many points as
  the coarse output. This is roughly the lowest coarse Chamfer any model can
  reach, so it shows how much of ``val_recon`` is fixed.
* ``no_motion`` — predict ES = ED.
* ``mean_disp`` — ED plus the mean ED→ES displacement of the fit set.
* ``linear`` — least-squares linear map from flattened ED to flattened ES,
  fitted on separate samples. On atlas data ES is an exact linear function of
  ED (docs/PLAN.md F2), so this should be near zero.

It also prints the dense-only mean nearest-neighbour distance in mm for each
substructure, and the per-dimension KL of the latent (active units).

Every checkpoint is scored on the fixed synthetic test set
(``TEST_SEED``/``TEST_LENGTH`` in ``datasets/point_cloud_dataset.py``); the
baselines are fitted on separate hearts drawn with ``--seed``. The table is also written as ``eval_baselines.tsv`` next to
each checkpoint.

Run from the repo root (on a compute node; see ``eval_slurm.sh``)::

    python scripts/eval_baselines.py checkpoints/<run>/best.pt [more.pt ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from datasets.point_cloud_dataset import (  # noqa: E402
    TEST_LENGTH,
    TEST_SEED,
    PointCloudDataset,
)
from models.loss import chamfer_distance  # noqa: E402
from models.vae import PointVAE  # noqa: E402

_NAMES = {3: ("LV", "RV", "EPI"), 4: ("LV", "RV", "RVFW", "EPI")}
_COLUMNS = (
    "vae_coarse",
    "vae_dense",
    "floor_coarse",
    "no_motion",
    "mean_disp",
    "linear",
)


def _build_data(
    n_fit: int, seed: int, merge_rvfw: bool, workers: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``n_fit`` fit hearts (``seed``), then the fixed test set; each ``(B, 4, N)``."""
    sets = [
        PointCloudDataset(
            _ROOT / "data",
            length=length,
            seed=s,
            cache=True,
            cache_workers=workers,
            merge_rvfw=merge_rvfw,
        )
        for length, s in ((n_fit, seed), (TEST_LENGTH, TEST_SEED))
    ]
    pairs = [ds[i] for ds in sets for i in range(len(ds))]
    ed = torch.stack([p[0] for p in pairs])
    es = torch.stack([p[1] for p in pairs])
    return ed, es


def _linear_map(ed_fit: torch.Tensor, es_fit: torch.Tensor, ed_test: torch.Tensor) -> torch.Tensor:
    """Least-squares (minimum-norm) linear ED→ES map on flattened xyz."""
    n, _, n_pts = ed_test.shape
    x = ed_fit[:, :3].reshape(ed_fit.shape[0], -1).double()
    y = es_fit[:, :3].reshape(es_fit.shape[0], -1).double()
    x_mean, y_mean = x.mean(0), y.mean(0)
    u, s, vh = torch.linalg.svd(x - x_mean, full_matrices=False)
    keep = s > s[0] * 1e-8
    print(f"linear baseline: ED rank {int(keep.sum())} from {x.shape[0]} fit samples")
    # Factored pseudo-inverse: never forms the (3N x 3N) map itself.
    coeff = (u[:, keep].T @ (y - y_mean)) / s[keep, None]  # (k, 3N)
    xt = ed_test[:, :3].reshape(n, -1).double()
    return (((xt - x_mean) @ vh[keep].T) @ coeff + y_mean).reshape(n, 3, n_pts).float()


def _chunked(fn, pred: torch.Tensor, target: torch.Tensor, device: str, chunk: int) -> float:
    """Mean over hearts of ``fn(pred, target)``, in chunks to bound memory."""
    total = 0.0
    for i in range(0, pred.shape[0], chunk):
        p, t = pred[i : i + chunk].to(device), target[i : i + chunk].to(device)
        total += fn(p, t).item() * p.shape[0]
    return total / pred.shape[0]


def _nn_mm(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Mean NN distance (mm) both ways: ``[pred->gt, gt->pred]``."""
    d = torch.cdist(p, t)
    return torch.stack([d.min(dim=2).values.mean(), d.min(dim=1).values.mean()])


def _points(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Select the ``(B, P, 3)`` points of one substructure from ``(B, 4, N)``."""
    return x[:, :3, mask].transpose(1, 2)


def _load_model(ckpt: dict, n_points: int, device: str) -> PointVAE:
    cfg = ckpt["config"]
    m = tuple(cfg["m_per_sub"]) if cfg.get("m_per_sub") is not None else cfg["m"]
    model = PointVAE(
        n_points=n_points,
        latent_dim=cfg["latent_dim"],
        m=m,
        normalize=cfg.get("normalize_coords", False),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def _predict(
    model: PointVAE, ed: torch.Tensor, batch: int, device: str
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run the model in eval mode (decodes the latent mean); outputs on CPU."""
    coarse, dense, mus, logvars = [], [], [], []
    for i in range(0, ed.shape[0], batch):
        c, d, mu, lv = model(ed[i : i + batch].to(device))
        if torch.is_tensor(c):  # uniform m: (B, S, P, 3) -> per-substructure list
            c = [c[:, s] for s in range(c.shape[1])]
            d = [d[:, s] for s in range(d.shape[1])]
        coarse.append([t.cpu() for t in c])
        dense.append([t.cpu() for t in d])
        mus.append(mu.cpu())
        logvars.append(lv.cpu())
    n_sub = len(coarse[0])
    return (
        [torch.cat([b[s] for b in coarse]) for s in range(n_sub)],
        [torch.cat([b[s] for b in dense]) for s in range(n_sub)],
        torch.cat(mus),
        torch.cat(logvars),
    )


def evaluate(
    ckpt_path: Path,
    ed: torch.Tensor,
    es: torch.Tensor,
    n_fit: int,
    batch: int,
    device: str,
) -> None:
    """Score one checkpoint and the baselines; print and save the table."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    labels = [float(l) for l in cfg["substructure_labels"]]
    names = _NAMES[len(labels)]
    print(
        f"\n=== {ckpt_path}  (epoch {ckpt['epoch'] + 1}, beta_max {cfg['beta_max']}, "
        f"latent {cfg['latent_dim']})"
    )

    ed_fit, es_fit = ed[:n_fit], es[:n_fit]
    ed_test, es_test = ed[n_fit:], es[n_fit:]
    node_labels = ed[0, 3]
    assert bool((es[:, 3] == node_labels).all()), "atlas hearts should share one layout"

    model = _load_model(ckpt, ed.shape[-1], device)
    coarse, dense, mu, logvar = _predict(model, ed_test, batch, device)
    lin = _linear_map(ed_fit, es_fit, ed_test)
    mean_disp = ed_test[:, :3] + (es_fit[:, :3] - ed_fit[:, :3]).mean(0)

    gen = torch.Generator().manual_seed(0)
    rows: dict[str, dict[str, float]] = {}
    mm_rows: dict[str, tuple[float, ...]] = {}
    for s, (name, label) in enumerate(zip(names, labels)):
        mask = node_labels == label
        target = _points(es_test, mask)
        sub = torch.randperm(target.shape[1], generator=gen)[: coarse[s].shape[1]]
        preds = {
            "vae_coarse": coarse[s],
            "vae_dense": dense[s],
            "floor_coarse": target[:, sub],
            "no_motion": _points(ed_test, mask),
            "mean_disp": _points(mean_disp, mask),
            "linear": _points(lin, mask),
        }
        rows[name] = {
            c: _chunked(chamfer_distance, p, target, device, batch) for c, p in preds.items()
        }
        nn = [
            _chunked(lambda p, t, k=k: _nn_mm(p, t)[k], dense[s], target, device, batch)
            for k in (0, 1)
        ]
        mm_rows[name] = (
            nn[0],  # pred -> GT
            nn[1],  # GT -> pred
            (_points(ed_test, mask) - target).norm(dim=-1).mean().item(),
            (_points(lin, mask) - target).norm(dim=-1).mean().item(),
        )
    rows["sum"] = {c: sum(r[c] for r in rows.values()) for c in _COLUMNS}

    header = "sub\t" + "\t".join(_COLUMNS)
    lines = [header] + [
        f"{name}\t" + "\t".join(f"{r[c]:.3f}" for c in _COLUMNS) for name, r in rows.items()
    ]
    print("\nChamfer distance (mm², mean over test hearts):")
    print("\n".join(lines))
    tot = rows["sum"]
    print(
        f"\nval_recon-equivalent (coarse + dense): {tot['vae_coarse'] + tot['vae_dense']:.2f}"
        f"   coarse floor: {tot['floor_coarse']:.2f}"
        f"   no-motion (as dense only): {tot['no_motion']:.2f}"
    )

    print("\nDense mean nearest-neighbour distance (mm) | per-node error (mm):")
    print("sub\tvae_pred->gt\tvae_gt->pred\tno_motion_node\tlinear_node")
    for name, v in mm_rows.items():
        print(f"{name}\t" + "\t".join(f"{x:.3f}" for x in v))

    kl_dim = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean(0)
    order = torch.argsort(kl_dim, descending=True)
    print(
        f"\nPer-dim KL (sorted): {np.round(kl_dim[order].numpy(), 2).tolist()}"
        f"\nActive dims (KL > 0.1): {int((kl_dim > 0.1).sum())}/{kl_dim.numel()}"
        f"   total KL: {kl_dim.sum().item():.2f}"
    )

    out = ckpt_path.parent / "eval_baselines.tsv"
    out.write_text("\n".join(lines) + "\n")
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--n-fit", type=int, default=3000, help="samples to fit baselines")
    parser.add_argument("--seed", type=int, default=12345, help="fit-set seed (≠ training seed)")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8, help="cache-build processes")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # Hearts are generated once per label scheme and shared by every checkpoint.
    data: dict[bool, tuple[torch.Tensor, torch.Tensor]] = {}
    for path in args.checkpoints:
        merge = bool(
            torch.load(path, map_location="cpu", weights_only=False)["config"].get(
                "merge_rvfw", False
            )
        )
        if merge not in data:
            print(f"Generating {args.n_fit + TEST_LENGTH} hearts (merge_rvfw={merge})...")
            data[merge] = _build_data(args.n_fit, args.seed, merge, args.workers)
        evaluate(path, *data[merge], n_fit=args.n_fit, batch=args.batch, device=device)


if __name__ == "__main__":
    main()
