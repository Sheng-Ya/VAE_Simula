"""Test whether a stronger-gradient loss cures the radial shrinkage (pred
smaller than GT). Trains a short model with recon_loss='chamfer' and tracks
per-substructure spread ratio (pred_radius / GT_radius; 1.0 = no shrink) vs the
converged DCD baseline (run 2059). Run from repo root, PYTHONPATH=repo root.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from configs.train_config import TrainConfig
from models import PointVAE
from train import Trainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


@torch.no_grad()
def spread_cover(model, loader):
    """Per-substructure (spread_ratio, coverRMS mm), averaged over loader."""
    model.eval()
    ratio = {n: [] for n in NAMES.values()}
    cover = {n: [] for n in NAMES.values()}
    for ed, es in loader:
        ed = ed.to(DEVICE)
        _, dense, _, _ = model(ed)
        for i, l in enumerate(LABELS):
            for b in range(ed.shape[0]):
                g = sub(es, b, l).to(DEVICE)
                p = dense[b, i]
                gr = (g - g.mean(0)).norm(dim=1).mean()
                pr = (p - p.mean(0)).norm(dim=1).mean()
                ratio[NAMES[l]].append((pr / gr).item())
                cover[NAMES[l]].append(torch.cdist(g, p).min(1).values.pow(2).mean().sqrt().item())
    return ({n: np.mean(ratio[n]) for n in NAMES.values()},
            {n: np.mean(cover[n]) for n in NAMES.values()})


def show(tag, ratio, cover):
    r = "  ".join(f"{n}:{ratio[n]*100:3.0f}%" for n in NAMES.values())
    c = "  ".join(f"{n}:{cover[n]:.1f}" for n in NAMES.values())
    print(f"  [{tag}] spread_ratio {r}   | coverRMS(mm) {c}")


def main():
    common = dict(batch_size=16, dataset_length=768, n_epochs=18, alpha_warmup=5,
                  latent_dim=32, m=128, lr_encoder=1e-3, lr_decoder=1e-3,
                  beta_max=0.01, cycle_steps=25, seed=0, device=DEVICE)

    ds_probe = Trainer(TrainConfig(checkpoint_dir="checkpoints/_smoke_probe", **common))
    val = ds_probe.val_loader
    n_pts = next(iter(val))[0].shape[-1]

    # baseline: converged DCD run 2059 (the shrunk one)
    ck = torch.load("checkpoints/2026-07-20_2059/best.pt", map_location=DEVICE)
    base = PointVAE(n_points=n_pts, latent_dim=ck["config"]["latent_dim"], m=ck["config"]["m"]).to(DEVICE)
    base.load_state_dict(ck["model_state_dict"])
    print("Baseline = converged DCD run 2059 (the shrunk one):")
    show("DCD conv", *spread_cover(base, val))

    print("\nTraining recon_loss='chamfer' (strong distance gradient):")
    trainer = Trainer(TrainConfig(checkpoint_dir="checkpoints/_smoke_cham",
                                  recon_loss="chamfer", **common))
    show("init", *spread_cover(trainer.model, trainer.val_loader))
    for epoch in range(common["n_epochs"]):
        trainer.train_epoch(epoch)
        trainer.val_epoch(epoch)
        if (epoch + 1) % 3 == 0:
            show(f"ep{epoch+1}", *spread_cover(trainer.model, trainer.val_loader))

    shutil.rmtree("checkpoints/_smoke_probe", ignore_errors=True)
    shutil.rmtree("checkpoints/_smoke_cham", ignore_errors=True)
    print("\n(target: spread_ratio -> 100%, coverRMS down, esp. RV which was 65%)")


if __name__ == "__main__":
    main()
