"""Smoke-test the `chamfer_crisp_rvfw5` experiment end-to-end through the Trainer:
plain Chamfer on the crisp decoder with the RVFW budget cut 8->5 (dense 128->80
pts). This isolates the RVFW-budget change from `chamfer_crisp` (which uses RVFW=8
-> 128 pts) and from `dwc_crisp` (which uses the density-weighted loss). Confirms
plain Chamfer wires through the list-output path, RVFW emits 80 points, and the
loss decreases. Tiny dataset / few epochs — plumbing + sanity check only.
Run from repo root:  .venv\\Scripts\\python.exe scripts\\smoke_chamfer_crisp_rvfw5.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.train_config import TrainConfig  # noqa: E402
from train import Trainer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0, 4.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "RVFW", 4.0: "EPI"}


@torch.no_grad()
def evaluate(model, loader):
    """Per-substructure coverage RMS + predicted point count (list-aware)."""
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
                g = es[b, :3, es[b, 3, :] == l].T.to(DEVICE)
                cov[NAMES[l]].append(torch.cdist(g, dense[i][b]).min(1).values)
    return ({n: torch.cat(v).pow(2).mean().sqrt().item() for n, v in cov.items()},
            pred_n)


def main() -> None:
    print(f"device={DEVICE}")
    cfg = TrainConfig(
        device=DEVICE, latent_dim=32, dataset_length=256, cache=True,
        batch_size=16, beta_max=0.01, cycle_steps=25,
        recon_loss="chamfer",
        m_per_sub=(94, 108, 5, 147), normalize_coords=True,
        n_epochs=6, alpha_start=0.0, alpha_warmup=2, lr_encoder=1e-3, lr_decoder=1e-3,
        checkpoint_dir="checkpoints/_smoke_chamfer_crisp_rvfw5", run_tag="smoke",
    )
    print(f"=== chamfer_crisp_rvfw5 smoke (m_per_sub={cfg.m_per_sub}, "
          f"normalize={cfg.normalize_coords}, loss={cfg.recon_loss}) ===", flush=True)
    trainer = Trainer(cfg)
    first = last = None
    for e in range(cfg.n_epochs):
        tr, _, _ = trainer.train_epoch(e)
        vr, _, _ = trainer.val_epoch(e)
        print(f"  epoch {e}: train_recon={tr:.3f}  val_recon={vr:.3f}", flush=True)
        first = tr if first is None else first
        last = tr

    cov, pn = evaluate(trainer.model, trainer.val_loader)
    for n in NAMES.values():
        print(f"  {n:5s} pred_pts={pn[n]:5d}  coverage={cov[n]:.2f} mm")
    shutil.rmtree("checkpoints/_smoke_chamfer_crisp_rvfw5", ignore_errors=True)

    assert pn["RVFW"] == 80, f"expected RVFW=80 pred pts, got {pn['RVFW']}"
    assert last < first, f"train_recon did not decrease ({first:.3f} -> {last:.3f})"
    print("\nOK: plain Chamfer trains through the crisp list-output path; "
          "RVFW=80 pts; loss decreasing.")


if __name__ == "__main__":
    main()
