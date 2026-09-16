"""Smoke-test the density-weighted Chamfer fine-tune: resume from a Chamfer
checkpoint, train a few epochs, and confirm it runs (no OOM), the loss is sane,
and the sparse regions (RV outflow tract / RVOT, thin RVFW) get BETTER coverage
without wrecking the dense bulk. Run from repo root, PYTHONPATH=.
"""
from __future__ import annotations

import shutil

import numpy as np
import torch

from configs.train_config import TrainConfig
from train import Trainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


@torch.no_grad()
def metrics(model, loader):
    """Per-substructure coverage RMS + RV tube/bulk split, over the loader."""
    model.eval()
    cov = {n: [] for n in NAMES.values()}
    tube, bulk = [], []
    for ed, es in loader:
        _, dense, _, _ = model(ed.to(DEVICE))
        for b in range(ed.shape[0]):
            for i, l in enumerate(LABELS):
                g = sub(es, b, l).to(DEVICE)
                c = torch.cdist(g, dense[b, i]).min(1).values
                cov[NAMES[l]].append(c)
                if l == 2.0:  # RV holds the outflow tract (RVOT) at high z
                    z = g[:, 2]
                    thr = torch.quantile(z, 0.85)
                    tube.append(c[z > thr])
                    bulk.append(c[z <= thr])
    out = {n: torch.cat(v).pow(2).mean().sqrt().item() for n, v in cov.items()}
    return out, (torch.cat(tube).pow(2).mean().sqrt().item(),
                 torch.cat(bulk).pow(2).mean().sqrt().item())


def show(tag, cov, tb):
    line = "  ".join(f"{n}={cov[n]:.2f}" for n in NAMES.values())
    print(f"[{tag}] coverRMS {line} | RV tube {tb[0]:.2f}  bulk {tb[1]:.2f} (mm)")


def main():
    cfg = TrainConfig(
        device=DEVICE, latent_dim=32, m=128, dataset_length=384, cache=True,
        batch_size=16, beta_max=0.01, cycle_steps=25,
        recon_loss="density_weighted_chamfer", dwc_radius=5.0, dwc_power=1.0,
        resume_from="checkpoints/2026-07-21_1219_cached/best.pt",  # Chamfer best (local)
        lr_encoder=1e-4, lr_decoder=1e-4,
        n_epochs=8, alpha_start=1.0, alpha_warmup=1,
        checkpoint_dir="checkpoints/_smoke_dwc",
    )
    print(f"device={DEVICE}  dwc_radius={cfg.dwc_radius} dwc_power={cfg.dwc_power}")
    trainer = Trainer(cfg)

    cov0, tb0 = metrics(trainer.model, trainer.val_loader)
    show("resumed Chamfer", cov0, tb0)
    for e in range(cfg.n_epochs):
        tr, _, _ = trainer.train_epoch(e)
        vr, _, _ = trainer.val_epoch(e)
        print(f"epoch {e + 1}: train_dwc={tr:.3f}  val_dwc={vr:.3f}")
    cov1, tb1 = metrics(trainer.model, trainer.val_loader)
    show("after DWC ft   ", cov1, tb1)

    print(f"\nRV tube {tb0[0]:.2f} -> {tb1[0]:.2f} mm   "
          f"RVFW {cov0['RVFW']:.2f} -> {cov1['RVFW']:.2f} mm   "
          f"(bulk {tb0[1]:.2f} -> {tb1[1]:.2f})")
    shutil.rmtree("checkpoints/_smoke_dwc", ignore_errors=True)
    print("OK: density-weighted Chamfer fine-tune ran end-to-end (no OOM), resume worked.")


if __name__ == "__main__":
    main()
