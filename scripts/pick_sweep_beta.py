"""Pick β from the atlas_sweep runs (docs/PLAN.md, "Choosing β").

Scores each run by its mean val_recon over the last 5 epochs: val_recon swings by
about ±10% between epochs (β=0.01 run, 2026-12-04), so a single best epoch would
let noise decide. Picks the largest β whose score is within +10% of the best.

    uv run scripts/pick_sweep_beta.py [checkpoints]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

LAST_N = 5
TOLERANCE = 0.10


def score(losses: pd.DataFrame, last_n: int = LAST_N) -> float:
    """Mean val_recon over the last ``last_n`` epochs."""
    return float(losses["val_recon"].tail(last_n).mean())


def pick_beta(scores: dict[float, float], tolerance: float = TOLERANCE) -> float:
    """Largest β whose score is within ``+tolerance`` of the best score."""
    best = min(scores.values())
    return max(b for b, s in scores.items() if s <= best * (1 + tolerance))


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "checkpoints")
    runs: dict[float, tuple[Path, pd.DataFrame]] = {}
    # Sorted by the timestamp prefix, so a rerun of a β replaces the older run.
    for tsv in sorted(root.glob("*_atlas_sweep_b*/losses.tsv")):
        losses = pd.read_csv(tsv, sep="\t")
        runs[float(losses["beta"].iloc[-1])] = (tsv.parent, losses)
    if not runs:
        raise SystemExit(f"No atlas_sweep runs under {root}/")

    scores = {b: score(df) for b, (_, df) in runs.items()}
    print(f"{'beta':>6}  {'epochs':>6}  {'val_recon':>9}  {'train_recon':>11}  run")
    for b in sorted(runs):
        run, df = runs[b]
        train = df["train_recon"].tail(LAST_N).mean()
        print(f"{b:>6g}  {len(df):>6}  {scores[b]:>9.2f}  {train:>11.2f}  {run.name}")
    print(f"(means over the last {LAST_N} epochs)")
    print(f"Chosen β = {pick_beta(scores):g} (largest within +{TOLERANCE:.0%} of the best)")


if __name__ == "__main__":
    main()
