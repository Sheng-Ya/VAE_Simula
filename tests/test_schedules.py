"""Tests for annealing schedules in models/schedules.py.

Covers:
- ``LinearSchedule``: linear ramp from alpha_start to alpha_end over warmup_steps.
- ``SigmoidSchedule``: smooth S-curve ramp over warmup_steps.
- ``StepSchedule``: jumps at predefined step milestones.
- ``CyclicalSchedule``: Fu et al. (2019) linear ramp + hold β schedule.

All schedules share the interface: ``schedule.get(step: int) -> float``.
"""

from __future__ import annotations

import pytest

from models.schedules import (
    CyclicalSchedule,
    LinearSchedule,
    SigmoidSchedule,
    StepSchedule,
)


# ---------------------------------------------------------------------------
# LinearSchedule
# ---------------------------------------------------------------------------


class TestLinearSchedule:
    """Linear ramp from alpha_start to alpha_end over warmup_steps, then held."""

    WARMUP = 100
    START = 0.0
    END = 1.0

    @pytest.fixture
    def sched(self) -> LinearSchedule:
        return LinearSchedule(
            alpha_start=self.START, alpha_end=self.END, warmup_steps=self.WARMUP
        )

    def test_returns_float(self, sched) -> None:
        assert isinstance(sched.get(0), float)

    def test_start_value(self, sched) -> None:
        assert sched.get(0) == pytest.approx(self.START)

    def test_end_value_at_warmup(self, sched) -> None:
        assert sched.get(self.WARMUP) == pytest.approx(self.END)

    def test_held_after_warmup(self, sched) -> None:
        assert sched.get(self.WARMUP * 10) == pytest.approx(self.END)

    def test_midpoint_value(self, sched) -> None:
        mid = (self.START + self.END) / 2.0
        assert sched.get(self.WARMUP // 2) == pytest.approx(mid, abs=1e-6)

    def test_monotone_non_decreasing(self, sched) -> None:
        vals = [sched.get(s) for s in range(0, self.WARMUP + 1)]
        for a, b in zip(vals, vals[1:]):
            assert b >= a - 1e-9


# ---------------------------------------------------------------------------
# SigmoidSchedule
# ---------------------------------------------------------------------------


class TestSigmoidSchedule:
    """Smooth S-curve ramp over warmup_steps."""

    WARMUP = 100
    START = 0.0
    END = 1.0

    @pytest.fixture
    def sched(self) -> SigmoidSchedule:
        return SigmoidSchedule(
            alpha_start=self.START, alpha_end=self.END, warmup_steps=self.WARMUP
        )

    def test_returns_float(self, sched) -> None:
        assert isinstance(sched.get(0), float)

    def test_start_value_exact(self, sched) -> None:
        """Normalised sigmoid must exactly equal alpha_start at step=0."""
        assert sched.get(0) == pytest.approx(self.START, abs=1e-6)

    def test_end_value_exact(self, sched) -> None:
        """Normalised sigmoid must exactly equal alpha_end at step=warmup_steps."""
        assert sched.get(self.WARMUP) == pytest.approx(self.END, abs=1e-6)

    def test_held_after_warmup(self, sched) -> None:
        assert sched.get(self.WARMUP * 10) == pytest.approx(self.END, abs=1e-6)

    def test_midpoint_near_half(self, sched) -> None:
        """At warmup_steps//2 the sigmoid should be near the midpoint."""
        mid = (self.START + self.END) / 2.0
        assert sched.get(self.WARMUP // 2) == pytest.approx(mid, abs=0.05)

    def test_monotone_non_decreasing(self, sched) -> None:
        vals = [sched.get(s) for s in range(0, self.WARMUP + 1)]
        for a, b in zip(vals, vals[1:]):
            assert b >= a - 1e-9


# ---------------------------------------------------------------------------
# StepSchedule
# ---------------------------------------------------------------------------


class TestStepSchedule:
    """Jumps to predefined values at milestone steps."""

    MILESTONES = [100, 200]
    VALUES = [0.0, 0.5, 1.0]

    @pytest.fixture
    def sched(self) -> StepSchedule:
        return StepSchedule(milestones=self.MILESTONES, values=self.VALUES)

    def test_returns_float(self, sched) -> None:
        assert isinstance(sched.get(0), float)

    def test_initial_value(self, sched) -> None:
        assert sched.get(0) == pytest.approx(self.VALUES[0])

    def test_before_first_milestone(self, sched) -> None:
        assert sched.get(self.MILESTONES[0] - 1) == pytest.approx(self.VALUES[0])

    def test_at_first_milestone(self, sched) -> None:
        assert sched.get(self.MILESTONES[0]) == pytest.approx(self.VALUES[1])

    def test_at_second_milestone(self, sched) -> None:
        assert sched.get(self.MILESTONES[1]) == pytest.approx(self.VALUES[2])

    def test_held_after_last_milestone(self, sched) -> None:
        assert sched.get(self.MILESTONES[-1] + 10_000) == pytest.approx(self.VALUES[-1])


# ---------------------------------------------------------------------------
# CyclicalSchedule  (Fu et al. 2019)
# ---------------------------------------------------------------------------


class TestCyclicalSchedule:
    """Linear ramp 0 → beta_max in first half, held at beta_max in second half."""

    BETA_MAX = 0.2
    CYCLE = 100  # must be even

    @pytest.fixture
    def sched(self) -> CyclicalSchedule:
        return CyclicalSchedule(beta_max=self.BETA_MAX, cycle_steps=self.CYCLE)

    def test_returns_float(self, sched) -> None:
        assert isinstance(sched.get(0), float)

    def test_starts_at_zero(self, sched) -> None:
        assert sched.get(0) == pytest.approx(0.0)

    def test_ramp_is_strictly_increasing(self, sched) -> None:
        """Values in [0, cycle_steps//2) must be strictly increasing."""
        half = self.CYCLE // 2
        vals = [sched.get(s) for s in range(half)]
        for a, b in zip(vals, vals[1:]):
            assert b > a

    def test_hold_phase_at_beta_max(self, sched) -> None:
        """From cycle_steps//2 to cycle_steps-1 the value must equal beta_max."""
        half = self.CYCLE // 2
        for s in range(half, self.CYCLE):
            assert sched.get(s) == pytest.approx(self.BETA_MAX)

    def test_resets_at_cycle_boundary(self, sched) -> None:
        assert sched.get(self.CYCLE) == pytest.approx(0.0)

    def test_second_cycle_identical_to_first(self, sched) -> None:
        for s in range(self.CYCLE):
            assert sched.get(s) == pytest.approx(sched.get(self.CYCLE + s))

    def test_ramp_near_end_close_to_beta_max(self, sched) -> None:
        """The last ramp step should be ≥ 90% of beta_max."""
        last_ramp = self.CYCLE // 2 - 1
        assert sched.get(last_ramp) >= 0.9 * self.BETA_MAX
