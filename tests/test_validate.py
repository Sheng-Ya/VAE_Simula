"""Smoke tests for scripts/validate_vae.py.

Verifies that:
1. The script is importable as a module (no top-level side-effects).
2. ``run()`` completes 5 training steps without raising an exception.
3. The total loss decreases over those 5 steps on a fixed-seed batch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add scripts/ to sys.path so validate_vae can be imported directly.
_SCRIPTS_DIR = Path(__file__).parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from validate_vae import run  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — use a tiny model so the test completes quickly on CPU.
# ---------------------------------------------------------------------------

_SMOKE_KWARGS = dict(
    n_steps=20,
    batch_size=2,
    lr=1e-4,         # lr=1e-3 diverges with tiny m=16 on atlas-scale coordinates
    n_sub_points=32,
    m=16,
    latent_dim=8,
    alpha_end=1.0,
    alpha_warmup=200,
    cycle_steps=100,
    beta_max=0.2,
    seed=0,
    save_figure=False,
    repeat_batch=True,   # same batch every step → reliable decrease
)


class TestValidateVaeSmoke:
    """Smoke tests: imports, runs, and basic numerical sanity checks."""

    @pytest.fixture(scope="class")
    def result(self):
        """Run validate_vae.run() once and cache the result dict."""
        return run(**_SMOKE_KWARGS)

    def test_returns_dict(self, result) -> None:
        assert isinstance(result, dict)

    def test_losses_key_present(self, result) -> None:
        assert "losses" in result

    def test_correct_number_of_steps(self, result) -> None:
        assert len(result["losses"]) == _SMOKE_KWARGS["n_steps"]

    def test_all_losses_finite(self, result) -> None:
        import math
        for loss in result["losses"]:
            assert math.isfinite(loss), f"Non-finite loss encountered: {loss}"

    def test_loss_decreases_over_fixed_seed_batch(self, result) -> None:
        """Total loss at final step must be lower than at step 0."""
        assert result["losses"][-1] < result["losses"][0], (
            f"Expected loss to decrease: {result['losses'][0]:.4f} -> "
            f"{result['losses'][-1]:.4f}"
        )
