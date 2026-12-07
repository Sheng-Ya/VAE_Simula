"""Tests for scripts/pick_sweep_beta.py (β choice from the sweep)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from pick_sweep_beta import pick_beta, score  # noqa: E402


def test_score_is_mean_of_last_five_epochs() -> None:
    df = pd.DataFrame({"val_recon": [1000.0, 10, 20, 30, 40, 50]})
    assert score(df) == 30.0


def test_pick_beta_takes_largest_within_tolerance() -> None:
    # Best is 100; 0.1 is at +10% (inside), 0.2 is at +11% (outside).
    scores = {0.01: 100.0, 0.05: 104.0, 0.1: 110.0, 0.2: 111.0}
    assert pick_beta(scores) == 0.1
