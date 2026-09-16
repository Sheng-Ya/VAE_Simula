"""Smoke-test the 3-LABEL crisp path end-to-end through the Trainer: the dataset
merges the RV free wall into the RV label (RVFW 3 -> RV 2, EPI 4 -> 3) to match the
MVD disease cohort, and the decoder/loss run on 3 substructures with budgets
(94, 113, 147). Confirms:
  * the merged GT has ONLY labels {1, 2, 3} (no RVFW=3-as-freewall, no EPI=4),
  * the RV label now absorbs the free wall (~1724+78 = ~1802 points),
  * the decoder emits 3 substructures with dense counts 1504 / 1808 / 2352,
  * plain Chamfer trains through the 3-substructure list path and loss decreases.
Tiny dataset / few epochs — plumbing + sanity check only.
Run from repo root:  .venv\\Scripts\\python.exe scripts\\smoke_3label.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.train_config import TrainConfig  # noqa: E402
from datasets.point_cloud_dataset import PointCloudDataset  # noqa: E402
from train import Trainer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = [1.0, 2.0, 3.0]
NAMES = {1.0: "LV", 2.0: "RV", 3.0: "EPI"}


@torch.no_grad()
def evaluate(model, loader):
    """Per-substructure coverage RMS + predicted point count (3-label, list-aware)."""
    model.eval()
    cov = {n: [] for n in NAMES.values()}
    pred_n = {n: 0 for n in NAMES.values()}
    for ed, es in loader:
        _, dense, _, _ = model(ed.to(DEVICE))
        if torch.is_tensor(dense):
            dense = [dense[:, i] for i in range(dense.shape[1])]
        for i, l in enumerate(LABELS):
            pred_n[NAMES[l]] = dense[i].shape[1]
            for b in range(ed.shape[0]):
                g = es[b, :3, es[b, 3, :] == l].T.to(DEVICE)
                cov[NAMES[l]].append(torch.cdist(g, dense[i][b]).min(1).values)
    return ({n: torch.cat(v).pow(2).mean().sqrt().item() for n, v in cov.items()},
            pred_n)


def main() -> None:
    print(f"device={DEVICE}")

    # --- 1. dataset-level check: the merge produced a clean 3-label scheme ------
    ds = PointCloudDataset("data/", length=4, seed=0, merge_rvfw=True)
    _, es = ds[0]
    uniq = sorted(int(v) for v in torch.unique(es[3]))
    counts = {int(l): int((es[3] == l).sum()) for l in (1, 2, 3)}
    print(f"merged GT labels present: {uniq}  counts={counts}")
    assert uniq == [1, 2, 3], f"expected labels {{1,2,3}}, got {uniq}"
    # RV(2) should now be RV endo (~1724) + free wall (~78) ~= 1802.
    assert 1780 <= counts[2] <= 1830, f"RV+FW count {counts[2]} not ~1802"
    assert 1480 <= counts[1] <= 1520, f"LV count {counts[1]} not ~1500"
    assert 2330 <= counts[3] <= 2380, f"EPI count {counts[3]} not ~2358"

    # --- 2. end-to-end training through the Trainer ----------------------------
    cfg = TrainConfig(
        device=DEVICE, latent_dim=32, dataset_length=256, cache=True,
        batch_size=16, beta_max=0.01, cycle_steps=25,
        recon_loss="chamfer",
        merge_rvfw=True, substructure_labels=(1.0, 2.0, 3.0),
        m_per_sub=(94, 113, 147), normalize_coords=True,
        n_epochs=6, alpha_start=0.0, alpha_warmup=2, lr_encoder=1e-3, lr_decoder=1e-3,
        checkpoint_dir="checkpoints/_smoke_3label", run_tag="smoke",
    )
    print(f"=== 3-label smoke (m_per_sub={cfg.m_per_sub}, "
          f"labels={cfg.substructure_labels}, loss={cfg.recon_loss}) ===", flush=True)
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
        print(f"  {n:4s} pred_pts={pn[n]:5d}  coverage={cov[n]:.2f} mm")
    shutil.rmtree("checkpoints/_smoke_3label", ignore_errors=True)

    assert (pn["LV"], pn["RV"], pn["EPI"]) == (1504, 1808, 2352), \
        f"expected dense (1504, 1808, 2352), got {(pn['LV'], pn['RV'], pn['EPI'])}"
    assert last < first, f"train_recon did not decrease ({first:.3f} -> {last:.3f})"
    print("\nOK: RVFW merged into RV (3 labels); decoder emits 3 subs "
          "(1504/1808/2352); plain Chamfer trains; loss decreasing.")


if __name__ == "__main__":
    main()
