"""Plot the cyclical beta (KL-weight) schedule alongside val_KL for a run.

Reads a run's ``losses.tsv`` (which logs the actual per-epoch ``beta`` from the
CyclicalSchedule) and overlays it with ``val_kl`` so the KL sawtooth is visible.
Marks the ``best.pt`` epoch and reports which phase of the cycle it sits in
(ramp vs hold). Purely diagnostic; writes a PNG next to nothing (local path).

Usage::

    .venv\\Scripts\\python.exe scripts/plot_beta_kl_schedule.py RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

CYCLE_STEPS = 25  # config.cycle_steps for the production runs


def _read_tsv(path: Path) -> dict[str, list[float]]:
    lines = path.read_text().strip().splitlines()
    header = lines[0].split("\t")
    cols: dict[str, list[float]] = {h: [] for h in header}
    for row in lines[1:]:
        for h, v in zip(header, row.split("\t")):
            cols[h].append(float(v))
    return cols


def _best_epoch(run_dir: Path, cols: dict[str, list[float]]) -> tuple[int, str]:
    """Return (best_epoch_1indexed, source). Try best.pt; fall back to val_loss."""
    best_pt = run_dir / "best.pt"
    if best_pt.exists():
        try:
            import torch

            ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
            ep = ckpt.get("epoch")
            if ep is not None:
                return int(ep), "best.pt"
        except Exception as exc:  # noqa: BLE001
            print(f"  (could not read epoch from best.pt: {exc})")
    # Fallback: argmin val_loss among post-alpha-warmup epochs
    alpha = cols["alpha"]
    alpha_end = max(alpha)
    val_loss = cols["val_loss"]
    epochs = cols["epoch"]
    candidates = [
        (vl, int(ep)) for vl, ep, a in zip(val_loss, epochs, alpha) if a >= alpha_end
    ]
    _, ep = min(candidates)
    return ep, "argmin val_loss (post-warmup)"


def _phase(epoch_1indexed: int) -> tuple[str, float]:
    """Phase (ramp/hold) and fraction-of-beta_max at a 1-indexed epoch."""
    # losses.tsv logs epoch+1; the schedule is called with the 0-indexed loop var.
    loop_ep = epoch_1indexed - 1
    pos = loop_ep % CYCLE_STEPS
    half = CYCLE_STEPS // 2
    if pos < half:
        return "RAMP", pos / half
    return "HOLD", 1.0


def plot_run(run_dir: Path, ax: plt.Axes) -> None:
    cols = _read_tsv(run_dir / "losses.tsv")
    ep = cols["epoch"]
    beta = cols["beta"]
    val_kl = cols["val_kl"]
    beta_max = max(beta)

    best_ep, src = _best_epoch(run_dir, cols)
    phase, frac = _phase(best_ep)
    beta_at_best = beta_max * frac

    # Left axis: beta sawtooth
    ax.plot(ep, beta, color="tab:blue", lw=1.4, label="β (KL weight)")
    ax.set_ylabel("β  (KL weight)", color="tab:blue")
    ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_xlabel("epoch")
    ax.set_ylim(0, beta_max * 1.15)

    # Right axis: val_kl
    ax2 = ax.twinx()
    ax2.plot(ep, val_kl, color="tab:red", lw=1.2, alpha=0.8, label="val_KL")
    ax2.set_ylabel("val_KL  (nats)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    # Mark best epoch
    ax.axvline(best_ep, color="black", ls="--", lw=1.2)
    ax.annotate(
        f"best.pt = ep {best_ep}\n{phase} phase (β≈{beta_at_best:.4f})",
        xy=(best_ep, beta_max),
        xytext=(6, -4),
        textcoords="offset points",
        fontsize=8,
        va="top",
    )

    val_kl_at_best = val_kl[best_ep - 1] if best_ep - 1 < len(val_kl) else float("nan")
    ax.set_title(
        f"{run_dir.name}\n"
        f"β_max={beta_max:g} · cycle={CYCLE_STEPS} ep · "
        f"best ep{best_ep} ({src}) → {phase}, β≈{beta_at_best:.4f}, val_KL≈{val_kl_at_best:.1f}",
        fontsize=9,
    )
    print(
        f"{run_dir.name}: beta_max={beta_max:g}, best_epoch={best_ep} ({src}), "
        f"phase={phase}, beta_at_best={beta_at_best:.4f}, val_kl_at_best={val_kl_at_best:.1f}"
    )


def main(argv: list[str]) -> None:
    run_dirs = [Path(a) for a in argv]
    fig, axes = plt.subplots(len(run_dirs), 1, figsize=(11, 4 * len(run_dirs)))
    if len(run_dirs) == 1:
        axes = [axes]
    for run_dir, ax in zip(run_dirs, axes):
        plot_run(run_dir, ax)
    fig.tight_layout()
    out = Path("checkpoints") / "beta_kl_schedule.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\nsaved -> {out.resolve()}")


if __name__ == "__main__":
    main(sys.argv[1:])
