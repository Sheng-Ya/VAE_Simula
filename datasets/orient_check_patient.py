"""Overlay ONE MVD patient against the atlas, BEFORE and AFTER rigid alignment,
so the orientation discrepancy (and the fix) is visible. You run it; it saves a
PNG you open. I don't read the data (memory vtk-mvd-access-boundary).

Top row  = atlas (blue) vs the patient's RAW ED cloud (orange)  -> the discrepancy.
Bottom row = atlas (blue) vs the patient AFTER ICP alignment (orange) -> the fix.
Both centred + unit-scaled (the model's normalization) so only orientation/shape
differ, not position/size.

Usage:
    python datasets/orient_check_patient.py datasets/VTK_MVD/187
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets.align import align_to_atlas, atlas_reference  # noqa: E402
from datasets.mvd_dataset import load_patient  # noqa: E402

VIEWS = [(10, -60), (10, 30), (90, -90)]


def unit(p: np.ndarray) -> np.ndarray:
    p = p - p.mean(0)
    return p / (np.abs(p).max() or 1.0)


def main() -> None:
    patient_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("datasets/VTK_MVD/187")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("needs matplotlib:  uv pip install matplotlib")

    ed_raw, es_raw, meta = load_patient(patient_dir, target_counts=None)
    ed_al, _, angle = align_to_atlas(ed_raw, es_raw)
    atlas_xyz, _ = atlas_reference()

    atlas = unit(atlas_xyz)
    mvd_raw = unit(ed_raw[:3].T.numpy())
    mvd_al = unit(ed_al[:3].T.numpy())
    print(f"patient {meta['patient']}: ICP rotation to atlas = {angle:.1f} deg")

    fig = plt.figure(figsize=(15, 10))
    rows = [("BEFORE (raw)", mvd_raw), ("AFTER alignment", mvd_al)]
    for r, (label, mvd) in enumerate(rows):
        for k, (elev, azim) in enumerate(VIEWS):
            ax = fig.add_subplot(2, 3, r * 3 + k + 1, projection="3d")
            ax.scatter(*atlas.T, s=2, c="tab:blue", alpha=0.3, label="atlas")
            ax.scatter(*mvd.T, s=2, c="tab:orange", alpha=0.3, label="MVD")
            ax.view_init(elev=elev, azim=azim)
            ax.set_box_aspect((1, 1, 1))
            for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                lim(-1, 1)
            ax.set_title(f"{label}  (elev={elev}, azim={azim})", fontsize=9)
            if r == 0 and k == 0:
                ax.legend(markerscale=3)
    fig.suptitle(f"Patient {meta['patient']} vs atlas — rotation {angle:.1f}° "
                 f"before, ~0° after", fontsize=13)
    plt.tight_layout()
    out = Path(__file__).resolve().parent / f"_orient_check_{meta['patient']}.png"
    plt.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved -> {out}\n(top row = discrepancy, bottom row = after alignment)")


if __name__ == "__main__":
    main()
