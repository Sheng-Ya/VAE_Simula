"""Isolation experiment: is our ED->ES diffuseness *prediction difficulty* or
*decoder capacity*?

Trains two models with an IDENTICAL recipe, differing only in the input:
  * ED->ES : input ED, target ES  (our real predictive task)
  * ES->ES : input ES, target ES  (autoencoder, like Beetz — answer is in the input)

Both are scored on the same target (ES), so the only variable is the input.
If ES->ES is much sharper, the diffuseness is prediction difficulty, not the
decoder. Run from repo root, PYTHONPATH=.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Make the repo root importable when run as `python scripts/...` (no PYTHONPATH).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datasets.point_cloud_dataset import PointCloudDataset
from models import PointVAE
from models.loss import chamfer_distance, kl_divergence

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}

# Recipe (identical for both arms — the only variable is the input phase).
# Defaults sized for the lab 5090s; matches the Exp3 chamfer-from-scratch recipe.
LENGTH = 4096
EPOCHS = 100
BATCH = 64
WARMUP = 20
BETA = 0.01


def targets_from(x: torch.Tensor):
    """(B,4,N) -> list of (B,Q,3), one per substructure."""
    return [torch.stack([x[b, :3, x[b, 3, :] == l].T for b in range(x.shape[0])], 0)
            for l in LABELS]


def train_model(input_phase: str, train_loader, n_points):
    torch.manual_seed(0)  # identical init for both models
    model = PointVAE(n_points=n_points, latent_dim=32, m=128).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(EPOCHS):
        alpha = min(1.0, (epoch + 1) / WARMUP)
        model.train()
        for ed, es in train_loader:
            ed, es = ed.to(DEVICE), es.to(DEVICE)
            inp = ed if input_phase == "ed" else es
            coarse, dense, mu, logvar = model(inp)
            tg = targets_from(es)                       # target is ALWAYS ES
            recon = torch.zeros((), device=DEVICE)
            for i in range(4):
                recon = recon + chamfer_distance(coarse[:, i], tg[i])
                recon = recon + alpha * chamfer_distance(dense[:, i], tg[i])
            loss = recon + BETA * kl_divergence(mu, logvar)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def evaluate(model, input_phase, val_loader):
    model.eval()
    acc = {n: dict(t2p=0.0, p2t=0.0) for n in NAMES.values()}
    nb = 0
    for ed, es in val_loader:
        ed, es = ed.to(DEVICE), es.to(DEVICE)
        inp = ed if input_phase == "ed" else es
        _, dense, _, _ = model(inp)
        for i, l in enumerate(LABELS):
            n = NAMES[l]
            for b in range(ed.shape[0]):
                g = es[b, :3, es[b, 3, :] == l].T
                D = torch.cdist(g, dense[b, i])
                acc[n]["t2p"] += D.min(1).values.pow(2).mean().item()
                acc[n]["p2t"] += D.min(0).values.pow(2).mean().item()
        nb += ed.shape[0]
    for n in acc:
        acc[n]["t2p"] /= nb
        acc[n]["p2t"] /= nb
    return acc


def fmt(tag, acc):
    lines = [f"=== {tag} ==="]
    lines.append(f"{'sub':5s} {'cover':>6s} {'prec':>6s}  (mm)")
    for n in NAMES.values():
        lines.append(f"{n:5s} {np.sqrt(acc[n]['t2p']):6.2f} {np.sqrt(acc[n]['p2t']):6.2f}")
    cov = np.sqrt(np.mean([acc[n]["t2p"] for n in acc]))
    prec = np.sqrt(np.mean([acc[n]["p2t"] for n in acc]))
    lines.append(f"  mean coverage RMS = {cov:.2f} mm   mean precision RMS = {prec:.2f} mm")
    return "\n".join(lines), cov, prec


TAGS = {"ed": "ED->ES (prediction, our task)",
        "es": "ES->ES (autoencoder, Beetz-style)"}


def _arm_path(phase):
    return f"checkpoints/_es_sanity_{phase}.txt"


def _write_arm(phase, block, cov, prec):
    with open(_arm_path(phase), "w") as f:
        f.write(block + f"\nCOVER {cov:.4f} PREC {prec:.4f}\n")


def _read_arm(phase):
    for line in open(_arm_path(phase)):
        if line.startswith("COVER"):
            p = line.split()
            return float(p[1]), float(p[3])
    raise ValueError(f"no COVER line in {_arm_path(phase)}")


def verdict():
    cov_p, _ = _read_arm("ed")
    cov_a, _ = _read_arm("es")
    print(f"ED->ES prediction    mean coverage {cov_p:.2f} mm")
    print(f"ES->ES autoencoder   mean coverage {cov_a:.2f} mm")
    if cov_a < 0.75 * cov_p:
        print("=> ES->ES is much sharper: the diffuseness is PREDICTION DIFFICULTY, "
              "not decoder capacity.")
    else:
        print("=> ES->ES is NOT much sharper: decoder/loss capacity is the limit "
              "(prediction difficulty is not the main story).")


def main():
    arg = sys.argv[1].lower() if len(sys.argv) > 1 else "both"
    if arg == "verdict":
        verdict()
        return
    if arg not in ("ed", "es", "both"):
        raise SystemExit("usage: es_autoencoder_sanity.py [ed|es|both|verdict]")

    t0 = time.time()
    ds = PointCloudDataset("data/", length=LENGTH, seed=42, cache=True)
    n_val = max(1, len(ds) // 10)
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
    n_points = ds[0][0].shape[-1]
    print(f"device={DEVICE}  length={LENGTH} epochs={EPOCHS} batch={BATCH}  arm={arg}", flush=True)

    for phase in (["ed", "es"] if arg == "both" else [arg]):
        print(f"training {TAGS[phase]} ...", flush=True)
        m = train_model(phase, train_loader, n_points)
        acc = evaluate(m, phase, val_loader)
        block, cov, prec = fmt(TAGS[phase], acc)
        print(block + "\n", flush=True)
        _write_arm(phase, block, cov, prec)

    if arg == "both":
        verdict()
    else:
        print(f"[{arg} arm done] wrote {_arm_path(arg)}. Run the other arm on the 2nd GPU, "
              f"then: uv run python scripts/es_autoencoder_sanity.py verdict", flush=True)
    print(f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
