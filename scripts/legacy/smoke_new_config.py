"""Local smoke test for the Experiment #2 config (dcd_alpha=0.004, m=128,
lr_encoder=1e-3). Trains a few epochs on a small dataset and tracks the
per-substructure coverage/precision RMS (mm) so we can see whether the RV
error (stuck ~15mm under the old saturated loss) now actually decreases.

Run from repo root with PYTHONPATH=repo root, local RTX 4060 venv.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from configs.train_config import TrainConfig
from train import Trainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


def stack_sub(t, label):
    return torch.stack([t[b, :3, t[b, 3, :] == label].T for b in range(t.shape[0])], 0)


@torch.no_grad()
def eval_rms(model, loader) -> dict:
    """Per-substructure (coverage_mm, precision_mm) of the dense prediction."""
    model.eval()
    acc = {NAMES[l]: [0.0, 0.0] for l in LABELS}
    nb = 0
    for ed, es in loader:
        ed, es = ed.to(DEVICE), es.to(DEVICE)
        _, dense, _, _ = model(ed)
        for i, label in enumerate(LABELS):
            pred, tgt = dense[:, i], stack_sub(es, label)
            p_sq = (pred**2).sum(-1, keepdim=True)
            t_sq = (tgt**2).sum(-1, keepdim=True)
            d2 = (p_sq + t_sq.transpose(1, 2) - 2 * torch.bmm(pred, tgt.transpose(1, 2))).clamp(min=0)
            acc[NAMES[label]][0] += d2.min(1).values.mean().item()  # coverage (t2p)
            acc[NAMES[label]][1] += d2.min(2).values.mean().item()  # precision (p2t)
        nb += 1
    return {n: (np.sqrt(v[0] / nb), np.sqrt(v[1] / nb)) for n, v in acc.items()}


def show(tag, rms):
    cov = np.mean([rms[n][0] for n in rms])
    prec = np.mean([rms[n][1] for n in rms])
    per = "  ".join(f"{n}:{rms[n][0]:.1f}/{rms[n][1]:.1f}" for n in NAMES.values())
    print(f"  [{tag}] coverage/precision RMS (mm) | mean {cov:.1f}/{prec:.1f} | {per}")


def main() -> None:
    smoke_dir = Path("checkpoints/_smoke")
    cfg = TrainConfig(
        device=DEVICE,
        checkpoint_dir=str(smoke_dir),
        batch_size=16,          # 8GB laptop ceiling
        n_epochs=18,
        lr_encoder=1e-3,
        lr_decoder=1e-3,
        latent_dim=32,
        m=128,
        dcd_alpha=0.004,
        dataset_length=768,     # small for speed
        alpha_warmup=5,         # ramp fast so we see steady-state within the smoke
        beta_max=0.01,
        cycle_steps=25,
        recon_loss="density_aware_chamfer",
        seed=0,
    )
    print(f"device={DEVICE}  config: dcd_alpha={cfg.dcd_alpha} m={cfg.m} "
          f"lr_enc={cfg.lr_encoder}\n")
    trainer = Trainer(cfg)

    print("Per-substructure  coverage/precision RMS  (RV coverage is the key number)")
    show("init", eval_rms(trainer.model, trainer.val_loader))
    for epoch in range(cfg.n_epochs):
        tr, _, _ = trainer.train_epoch(epoch)
        vr, _, _ = trainer.val_epoch(epoch)
        if (epoch + 1) % 3 == 0 or epoch == cfg.n_epochs - 1:
            rms = eval_rms(trainer.model, trainer.val_loader)
            print(f"epoch {epoch + 1:2d}  train_recon={tr:.3f} val_recon={vr:.3f}")
            show(f"ep{epoch + 1}", rms)

    shutil.rmtree(smoke_dir, ignore_errors=True)
    print("\n(smoke checkpoints cleaned up)")


if __name__ == "__main__":
    main()
