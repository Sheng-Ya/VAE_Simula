"""Regenerate a run's loss_curves.png from its losses.tsv using the (fixed)
plot_losses helper. Useful for runs whose plot was made before the fix.

    PYTHONPATH=. python scripts/plot_losses_from_tsv.py [checkpoints/<run>]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from utils.helpers import plot_losses

run = Path(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/2026-07-21_1035")
df = pd.read_csv(run / "losses.tsv", sep="\t")
history = {
    "train_epochs": df["epoch"].tolist(),
    "val_epochs": df["epoch"].tolist(),
    "train_recon": df["train_recon"].tolist(),
    "train_kl": df["train_kl"].tolist(),
    "train_loss": df["train_loss"].tolist(),
    "val_recon": df["val_recon"].tolist(),
    "val_kl": df["val_kl"].tolist(),
    "val_loss": df["val_loss"].tolist(),
}
plot_losses(history, save_path=run / "loss_curves.png")
