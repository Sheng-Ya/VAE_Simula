"""Smoke-test the crispness levers end-to-end through the Trainer:
  #2 per-substructure point budgets (decoder returns lists), and
  #3 coordinate normalization (unit-scale in, mm out).
Confirms both wire through training + loss without crashing, that RVFW now gets
a small point budget (not 2048), and reports per-substructure coverage. Also
doubles as the evaluator for real crisp runs (handles list OR tensor outputs).
Run from repo root, PYTHONPATH=.
"""
from __future__ import annotations

import shutil

import torch

from configs.train_config import TrainConfig
from train import Trainer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


def sub(t, b, l):
    return t[b, :3, t[b, 3, :] == l].T.to(DEVICE)


@torch.no_grad()
def evaluate(model, loader):
    """Per-substructure coverage RMS + predicted point count. Handles list/tensor."""
    model.eval()
    cov = {n: [] for n in NAMES.values()}
    pred_n = {n: 0 for n in NAMES.values()}
    for ed, es in loader:
        _, dense, _, _ = model(ed.to(DEVICE))
        if torch.is_tensor(dense):
            dense = [dense[:, i] for i in range(4)]
        for i, l in enumerate(LABELS):
            pred_n[NAMES[l]] = dense[i].shape[1]
            for b in range(ed.shape[0]):
                g = sub(es, b, l)
                cov[NAMES[l]].append(torch.cdist(g, dense[i][b]).min(1).values)
    return ({n: torch.cat(v).pow(2).mean().sqrt().item() for n, v in cov.items()},
            pred_n)


def run(tag, **overrides):
    cfg = TrainConfig(
        device=DEVICE, latent_dim=32, dataset_length=256, cache=True,
        batch_size=16, beta_max=0.01, cycle_steps=25, recon_loss="chamfer",
        n_epochs=6, alpha_start=0.0, alpha_warmup=3, lr_encoder=1e-3, lr_decoder=1e-3,
        checkpoint_dir=f"checkpoints/_smoke_{tag}", run_tag=tag, **overrides,
    )
    print(f"\n=== {tag}  (m_per_sub={cfg.m_per_sub}, normalize={cfg.normalize_coords}) ===",
          flush=True)
    trainer = Trainer(cfg)
    for e in range(cfg.n_epochs):
        tr, _, _ = trainer.train_epoch(e)
        vr, _, _ = trainer.val_epoch(e)
    cov, pn = evaluate(trainer.model, trainer.val_loader)
    for n in NAMES.values():
        print(f"  {n:5s} pred_pts={pn[n]:5d}  coverage={cov[n]:.2f} mm")
    shutil.rmtree(f"checkpoints/_smoke_{tag}", ignore_errors=True)


def main():
    print(f"device={DEVICE}")
    # The combined crisp config (#2 budgets + #3 normalization). RVFW should show
    # ~128 predicted points (budget 8*16), not 2048.
    run("crisp", m_per_sub=(94, 108, 8, 147), normalize_coords=True)
    print("\nOK: budgets + normalization train end-to-end through the Trainer (no crash).")


if __name__ == "__main__":
    main()
