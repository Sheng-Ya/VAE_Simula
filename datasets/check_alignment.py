"""Report each MVD patient's TRUE rotation relative to the ATLAS (via label-aware
ICP), plus the nearest-neighbour residual to the atlas before/after alignment.
Run it; paste the table back — I don't open the data (memory
vtk-mvd-access-boundary).

Supersedes the earlier patient-11-reference version: #11 is itself tilted vs the
atlas, so measuring other patients against #11 understated the real offset. Here
every patient is measured against the canonical atlas mean shape — the frame the
model actually expects — so #11 will (correctly) show a non-zero angle too.

Reading it:
  * angle_to_atlas = ICP rotation needed to bring the raw patient into the atlas
    frame (how tilted it is).
  * nn_before / nn_after = mean label-aware nearest-neighbour distance to the atlas
    (unit-scaled) before vs after that rotation. after << before confirms the
    alignment genuinely seats the patient on the atlas.

Usage:
    python datasets/check_alignment.py datasets/VTK_MVD
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets.align import align_to_atlas, atlas_reference  # noqa: E402
from datasets.mvd_dataset import load_patient, patient_dirs  # noqa: E402

LABELS = (1.0, 2.0, 3.0)


def unit(p: np.ndarray) -> np.ndarray:
    p = p - p.mean(0)
    return p / (np.abs(p).max() or 1.0)


def nn_residual(xyz: np.ndarray, lbl: np.ndarray,
                atlas_xyz: np.ndarray, atlas_lbl: np.ndarray) -> float:
    """Mean label-aware nearest-neighbour distance from a cloud to the atlas
    (both centred+unit-scaled)."""
    from scipy.spatial import cKDTree

    p, a = unit(xyz), unit(atlas_xyz)
    trees = {l: cKDTree(a[atlas_lbl == l]) for l in LABELS if (atlas_lbl == l).any()}
    dists = []
    for l in trees:
        d, _ = trees[l].query(p[lbl == l])
        dists.append(d)
    return float(np.concatenate(dists).mean())


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("datasets/VTK_MVD")
    pds = patient_dirs(root)
    if not pds:
        sys.exit(f"no patient folders under {root}")
    atlas_xyz, atlas_lbl = atlas_reference()

    print(f"reference = ATLAS canonical mean shape ({len(pds)} patients)\n")
    print(f"{'patient':>8s} {'angle_to_atlas':>14s} {'nn_before':>10s} {'nn_after':>9s}"
          "  verdict")
    worst = 0.0
    for pd in pds:
        ed_raw, es_raw, meta = load_patient(pd, target_counts=None)
        ed_al, _, angle = align_to_atlas(ed_raw, es_raw)
        nb = nn_residual(ed_raw[:3].T.numpy(), ed_raw[3].numpy(), atlas_xyz, atlas_lbl)
        na = nn_residual(ed_al[:3].T.numpy(), ed_al[3].numpy(), atlas_xyz, atlas_lbl)
        worst = max(worst, angle)
        verdict = "aligned ✓" if na < nb * 0.7 else "check (little improvement)"
        print(f"{meta['patient']:>8s} {angle:14.1f} {nb:10.3f} {na:9.3f}  {verdict}")

    print(f"\nlargest raw rotation vs atlas = {worst:.1f} deg  "
          "(this is the true offset the alignment removes).")
    print("If nn_after << nn_before for all, alignment is working -> flip align=True "
          "in the loader and proceed to OOD scoring.")


if __name__ == "__main__":
    main()
