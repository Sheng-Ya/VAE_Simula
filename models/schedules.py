"""Annealing schedules for α (reconstruction weight) and β (KL weight).

All schedules share the interface::

    schedule.get(step: int) -> float

Available schedules
-------------------
``LinearSchedule``
    Ramps linearly from ``alpha_start`` to ``alpha_end`` over ``warmup_steps``,
    then holds at ``alpha_end``.

``SigmoidSchedule``
    Smooth S-curve (normalised sigmoid) ramp from ``alpha_start`` to
    ``alpha_end`` over ``warmup_steps``, then holds at ``alpha_end``.
    The sigmoid is normalised so that the schedule equals exactly
    ``alpha_start`` at step 0 and ``alpha_end`` at step ``warmup_steps``.

``StepSchedule``
    Jumps between fixed values at predefined step milestones.  Provide
    ``milestones=[m1, m2, ...]`` and ``values=[v0, v1, v2, ...]`` where
    ``len(values) == len(milestones) + 1``.  The schedule returns ``v0``
    for ``step < m1``, ``v1`` for ``m1 <= step < m2``, etc.

``CyclicalSchedule``
    Fu et al. (2019) linear-ramp + hold β schedule.  Each cycle of
    ``cycle_steps`` steps consists of:
    - First half: linear ramp from 0 to ``beta_max``.
    - Second half: held at ``beta_max``.
    The pattern repeats every ``cycle_steps`` steps.

Reference
---------
Fu, H. et al. (2019). "Cyclical Annealing Schedule: A Simple Approach to
Mitigating KL Vanishing." NAACL-HLT 2019.
"""

from __future__ import annotations

import math


class LinearSchedule:
    """Linear ramp from ``alpha_start`` to ``alpha_end`` over ``warmup_steps``.

    Args:
        alpha_start: Initial value returned at step 0. Defaults to 0.0.
        alpha_end: Final value returned at step ≥ ``warmup_steps``. Defaults
            to 1.0.
        warmup_steps: Number of steps over which the ramp occurs. Defaults to
            1000.
    """

    def __init__(
        self,
        alpha_start: float = 0.0,
        alpha_end: float = 1.0,
        warmup_steps: int = 1000,
    ) -> None:
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end
        self.warmup_steps = warmup_steps

    def get(self, step: int) -> float:
        """Return the schedule value at ``step``.

        Args:
            step: Current training step (0-indexed).

        Returns:
            Float schedule value in ``[alpha_start, alpha_end]``.
        """
        t = min(step, self.warmup_steps) / max(self.warmup_steps, 1)
        return float(self.alpha_start + (self.alpha_end - self.alpha_start) * t)


class SigmoidSchedule:
    """Smooth S-curve ramp from ``alpha_start`` to ``alpha_end``.

    Uses a normalised sigmoid (shifted and scaled so the output equals exactly
    ``alpha_start`` at step 0 and ``alpha_end`` at step ``warmup_steps``), then
    holds at ``alpha_end``.

    Args:
        alpha_start: Initial value returned at step 0. Defaults to 0.0.
        alpha_end: Final value returned at step ≥ ``warmup_steps``. Defaults
            to 1.0.
        warmup_steps: Number of steps over which the ramp occurs. Defaults to
            1000.
    """

    # Sigmoid evaluated at the rescaled endpoints (±5) for normalisation.
    _SIG_0: float = 1.0 / (1.0 + math.exp(5.0))   # sigma(-5)
    _SIG_1: float = 1.0 / (1.0 + math.exp(-5.0))  # sigma(+5)

    def __init__(
        self,
        alpha_start: float = 0.0,
        alpha_end: float = 1.0,
        warmup_steps: int = 1000,
    ) -> None:
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end
        self.warmup_steps = warmup_steps

    def get(self, step: int) -> float:
        """Return the schedule value at ``step``.

        Args:
            step: Current training step (0-indexed).

        Returns:
            Float schedule value in ``[alpha_start, alpha_end]``.
        """
        t = min(step, self.warmup_steps) / max(self.warmup_steps, 1)
        # Sigmoid over [−5, +5] centred at t = 0.5
        sig = 1.0 / (1.0 + math.exp(-10.0 * (t - 0.5)))
        # Normalise to [0, 1] so endpoints are exact
        normalised = (sig - self._SIG_0) / (self._SIG_1 - self._SIG_0)
        return float(self.alpha_start + (self.alpha_end - self.alpha_start) * normalised)


class StepSchedule:
    """Step schedule that jumps at predefined milestones.

    Args:
        milestones: Sorted list of step values at which the schedule jumps.
        values: List of values with ``len(values) == len(milestones) + 1``.
            ``values[0]`` is returned for ``step < milestones[0]``;
            ``values[i]`` for ``milestones[i-1] <= step < milestones[i]``;
            ``values[-1]`` for ``step >= milestones[-1]``.

    Raises:
        ValueError: If ``len(values) != len(milestones) + 1``.
    """

    def __init__(self, milestones: list[int], values: list[float]) -> None:
        if len(values) != len(milestones) + 1:
            raise ValueError(
                f"len(values) must be len(milestones) + 1, "
                f"got {len(values)} and {len(milestones)}"
            )
        self.milestones = milestones
        self.values = values

    def get(self, step: int) -> float:
        """Return the schedule value at ``step``.

        Args:
            step: Current training step (0-indexed).

        Returns:
            Float schedule value determined by ``milestones`` and ``values``.
        """
        val = self.values[0]
        for milestone, value in zip(self.milestones, self.values[1:]):
            if step >= milestone:
                val = value
        return float(val)


class CyclicalSchedule:
    """Fu et al. (2019) linear-ramp + hold β annealing schedule.

    Each cycle of ``cycle_steps`` steps is divided into:
    - **First half** (steps 0 … cycle_steps//2 − 1): β ramps linearly from
      0 to ``beta_max``.
    - **Second half** (steps cycle_steps//2 … cycle_steps − 1): β is held at
      ``beta_max``.

    The pattern repeats every ``cycle_steps`` steps.

    Args:
        beta_max: Maximum β value (held during the second half of each cycle).
            Defaults to 0.2.
        cycle_steps: Total number of steps per cycle. Should be even. Defaults
            to 1000.
    """

    def __init__(self, beta_max: float = 0.2, cycle_steps: int = 1000) -> None:
        self.beta_max = beta_max
        self.cycle_steps = cycle_steps
        self._half = cycle_steps // 2

    def get(self, step: int) -> float:
        """Return the β schedule value at ``step``.

        Args:
            step: Current training step (0-indexed).

        Returns:
            Float β value in ``[0, beta_max]``.
        """
        pos = step % self.cycle_steps
        if pos < self._half:
            return float(self.beta_max * pos / self._half)
        return float(self.beta_max)
