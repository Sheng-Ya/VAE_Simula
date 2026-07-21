"""Smoke-test the EMD fine-tune pipeline: resume from a Chamfer checkpoint,
train a few epochs with EMD (eps=40), and confirm it runs (no OOM), the loss is
sane, and the RV tube coverage doesn't blow up. Run from repo root, PYTHONPATH=.
"""
from __future__ import annotations

import shutil

import torch

from configs.train_config import TrainConfig
from train import Trainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T


@torch.no_grad()
def rv_tube_cover(model, loader):
    model.eval()
    tube, bulk = [], []
    for ed, es in loader:
        _, dense, _, _ = model(ed.to(DEVICE))
        for b in range(ed.shape[0]):
            g = sub(es, b, 2.0).to(DEVICE)  # RV
            cover = torch.cdist(g, dense[b, 1]).min(1).values
            z = g[:, 2]
            thr = torch.quantile(z, 0.85)
            tube.append(cover[z > thr])
            bulk.append(cover[z <= thr])
    return (torch.cat(tube).pow(2).mean().sqrt().item(),
            torch.cat(bulk).pow(2).mean().sqrt().item())


def main():
    cfg = TrainConfig(
        device=DEVICE, latent_dim=32, m=128, dataset_length=256, cache=True,
        batch_size=8, beta_max=0.01, cycle_steps=25,
        recon_loss="emd", emd_eps=40.0, emd_n_iters=50,
        resume_from="checkpoints/2026-07-21_1035/best.pt",  # a Chamfer best.pt (local)
        lr_encoder=1e-4, lr_decoder=1e-4,
        n_epochs=4, alpha_start=1.0, alpha_warmup=1,
        checkpoint_dir="checkpoints/_smoke_emd",
    )
    print(f"device={DEVICE}  EMD eps={cfg.emd_eps} n_iters={cfg.emd_n_iters}")
    trainer = Trainer(cfg)

    tube0, bulk0 = rv_tube_cover(trainer.model, trainer.val_loader)
    print(f"[resumed Chamfer] RV tube {tube0:.2f} mm | bulk {bulk0:.2f} mm")
    for e in range(cfg.n_epochs):
        tr, _, _ = trainer.train_epoch(e)
        vr, _, _ = trainer.val_epoch(e)
        print(f"epoch {e + 1}: train_emd={tr:.3f}  val_emd={vr:.3f}")
    tube1, bulk1 = rv_tube_cover(trainer.model, trainer.val_loader)
    print(f"[after EMD ft   ] RV tube {tube1:.2f} mm | bulk {bulk1:.2f} mm")

    shutil.rmtree("checkpoints/_smoke_emd", ignore_errors=True)
    print("\nOK: EMD fine-tune ran end-to-end (no OOM), resume worked.")


if __name__ == "__main__":
    main()
