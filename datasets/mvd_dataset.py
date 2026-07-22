"""Load the MVD disease-cohort VTK meshes into atlas-matched ``(4, N)`` ED/ES
tensors for the trained 3-label PointVAE (Task 2 of the brief).

Per patient, biv-me provides three surface meshes over a full cardiac cycle:
``LV_ENDOCARDIAL`` (the RV free wall is already embedded in ``RV_ENDOCARDIAL``) and
``EPICARDIAL``, one ``*.vtk`` per frame. This module turns a patient folder into a
coupled ``(ed, es)`` pair of ``(4, N)`` float32 tensors — channels x, y, z, label
with labels ``{1=LV, 2=RV(+free wall), 3=EPI}`` — matching what
``PointCloudDataset(merge_rvfw=True)`` produces for the healthy atlas, so the ED
tensor can be fed straight into the trained ``chamfer_crisp_3label`` model.

Established from inspection (see memory mvd-data-ingestion):
  * ED = frame 0 (R-wave/acquisition convention; verified diastolic for all
    patients). ES = the frame with the smallest LV cavity volume.
  * The MVD meshes share a fixed template (identical point counts across frames
    AND patients: LV 1572 / RV 1956 / EPI 2502), so a fixed index subset picked
    once and applied to both ED and ES preserves point correspondence.
  * MVD is in mm and in the SAME anatomical orientation as the atlas (overlay
    confirmed), so no rigid alignment is needed — the model's own centre+unit-
    scale normalization handles position and size.

NOTE (data access): per memory vtk-mvd-access-boundary the assistant does not open
these files; run the ``__main__`` self-test below and share its printed summary.

Usage (self-test):
    python datasets/mvd_dataset.py datasets/VTK_MVD
    python datasets/mvd_dataset.py datasets/VTK_MVD --match-atlas
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

# Allow running this file directly (`python datasets/mvd_dataset.py`): put the repo
# root on sys.path so the `from datasets.align import ...` in load_patient resolves
# in __main__ mode (when run as a script, sys.path[0] is datasets/, not the root).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# biv-me structure name -> our 3-label id. Order defines the point-cloud layout
# (label 1 block, then 2, then 3), matching the model's substructure ordering.
STRUCT_TO_LABEL: dict[str, float] = {
    "LV_ENDOCARDIAL": 1.0,
    "RV_ENDOCARDIAL": 2.0,
    "EPICARDIAL": 3.0,
}
#: Atlas 3-label point counts (from PointCloudDataset(merge_rvfw=True)); pass as
#: ``target_counts`` to make the MVD clouds density-match the healthy training set.
ATLAS_COUNTS: dict[float, int] = {1.0: 1500, 2.0: 1802, 3.0: 2358}

_NAME_RE = re.compile(r"^(?P<patient>.+?)_(?P<structure>.+)_(?P<index>\d+)\.vtk$",
                      re.IGNORECASE)


def _frames(patient_dir: Path, structure: str) -> list[tuple[int, Path]]:
    """Sorted ``(frame_index, path)`` for one structure in a patient folder."""
    out = []
    for f in patient_dir.glob("*.vtk"):
        m = _NAME_RE.match(f.name)
        if m and m.group("structure").upper() == structure:
            out.append((int(m.group("index")), f))
    return sorted(out)


def _read_points(path: Path, pv) -> np.ndarray:
    """The (N, 3) vertex array of a VTK surface."""
    return np.asarray(pv.read(str(path)).points, dtype=np.float32)


def _es_frame_pos(lv_frames: list[tuple[int, Path]], pv) -> int:
    """Position (0-based) of the end-systolic frame = smallest LV cavity volume.

    The endocardial surface is open at the valve plane, but that opening is ~constant
    across frames so the (signed) volume still tracks the cavity for finding the min.
    """
    vols = [abs(float(pv.read(str(p)).volume)) for _, p in lv_frames]
    return int(np.argmin(vols))


def _build_tensor(struct_pts: dict[str, np.ndarray]) -> torch.Tensor:
    """Stack per-structure ``(N_i, 3)`` point sets into a ``(4, N)`` tensor."""
    parts = []
    for struct, label in STRUCT_TO_LABEL.items():
        pts = struct_pts[struct]
        lbl = np.full((pts.shape[0], 1), label, dtype=np.float32)
        parts.append(np.concatenate([pts, lbl], axis=1))  # (N_i, 4)
    arr = np.concatenate(parts, axis=0).T  # (4, N)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _downsample_tensor(ed: torch.Tensor, es: torch.Tensor,
                       target_counts: dict[float, int], seed: int
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample each label block to ``target_counts`` using the SAME columns for
    ED and ES (preserves ED<->ES correspondence). Applied after alignment so the
    ICP runs on the full-resolution cloud."""
    rng = np.random.default_rng(seed)
    lbl = ed[3].numpy()
    cols = []
    for label in STRUCT_TO_LABEL.values():
        idx = np.where(lbl == label)[0]
        k = target_counts.get(label, len(idx))
        if k > len(idx):
            raise ValueError(f"label {label}: target {k} > available {len(idx)}")
        cols.append(np.sort(rng.choice(idx, k, replace=False)) if k < len(idx) else idx)
    cols = np.concatenate(cols)
    return ed[:, cols], es[:, cols]


def load_patient(
    patient_dir: str | Path,
    target_counts: dict[float, int] | None = None,
    seed: int = 0,
    align: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Load one patient's ED/ES clouds as ``(4, N)`` tensors.

    Args:
        patient_dir: Folder holding the patient's ``*.vtk`` frames.
        target_counts: Optional ``{label: n}`` per-structure downsample (e.g.
            :data:`ATLAS_COUNTS`) to density-match the healthy training set. The
            SAME chosen indices are applied to ED and ES, preserving correspondence.
            Defaults to None (keep every vertex).
        seed: RNG seed for the downsample index choice (deterministic per patient).
        align: If True (default), rigidly rotate the patient into the atlas's
            canonical orientation (label-aware ICP; see :mod:`datasets.align`). The
            atlas is canonical (~0 deg rotation spread) so the model has no rotation
            tolerance — leave this on for scoring. Applied to the full-resolution
            cloud before any downsample.

    Returns:
        ``(ed, es, meta)`` — two ``(4, N)`` float32 tensors and a dict with the
        patient id, ES frame index, whether/how much it was rotated, and per-label
        point counts.
    """
    try:
        import pyvista as pv
    except ImportError:
        raise SystemExit("needs pyvista:  uv pip install pyvista")

    patient_dir = Path(patient_dir)
    frames_by_struct = {s: _frames(patient_dir, s) for s in STRUCT_TO_LABEL}
    missing = [s for s, fr in frames_by_struct.items() if not fr]
    if missing:
        raise ValueError(f"{patient_dir.name}: missing structures {missing}")

    lv_frames = frames_by_struct["LV_ENDOCARDIAL"]
    ed_pos = 0  # frame 0 = ED (acquisition convention; verified diastolic)
    es_pos = _es_frame_pos(lv_frames, pv)
    ed_frame = lv_frames[ed_pos][0]
    es_frame = lv_frames[es_pos][0]

    ed_pts = {s: _read_points(fr[ed_pos][1], pv) for s, fr in frames_by_struct.items()}
    es_pts = {s: _read_points(fr[es_pos][1], pv) for s, fr in frames_by_struct.items()}

    ed = _build_tensor(ed_pts)
    es = _build_tensor(es_pts)

    angle = None
    if align:
        from datasets.align import align_to_atlas
        ed, es, angle = align_to_atlas(ed, es)

    if target_counts is not None:
        ed, es = _downsample_tensor(ed, es, target_counts, seed)

    meta = {
        "patient": patient_dir.name,
        "ed_frame": ed_frame,
        "es_frame": es_frame,
        "aligned": align,
        "align_angle": None if angle is None else round(float(angle), 1),
        "counts": {int(l): int((ed[3] == l).sum()) for l in STRUCT_TO_LABEL.values()},
    }
    return ed, es, meta


def patient_dirs(root: str | Path) -> list[Path]:
    """Patient sub-folders under ``root``.

    Prefers vtk-containing sub-folders (the cohort layout: one folder per patient),
    so stray ``*.vtk`` files sitting loose in ``root`` are ignored when sub-folders
    exist. Only if there are NO such sub-folders is ``root`` itself treated as a
    single patient folder (so pointing directly at one patient's dir still works).
    """
    root = Path(root)
    dirs = [d for d in root.iterdir() if d.is_dir() and any(d.glob("*.vtk"))]
    if dirs:
        return sorted(dirs, key=lambda d: (len(d.name), d.name))
    if any(root.glob("*.vtk")):
        return [root]
    return []


def iter_patients(root: str | Path, target_counts: dict[float, int] | None = None,
                  align: bool = True):
    """Yield ``(ed, es, meta)`` for every patient under ``root``."""
    for pd in patient_dirs(root):
        yield load_patient(pd, target_counts=target_counts, align=align)


def _main() -> None:
    ap = argparse.ArgumentParser(description="Self-test the MVD loader.")
    ap.add_argument("root", help="datasets/VTK_MVD or a single patient folder")
    ap.add_argument("--match-atlas", action="store_true",
                    help="downsample each structure to the atlas counts "
                         f"{ATLAS_COUNTS}")
    ap.add_argument("--no-align", action="store_true",
                    help="skip the rigid alignment to the atlas frame (debug)")
    args = ap.parse_args()

    tc = ATLAS_COUNTS if args.match_atlas else None
    align = not args.no_align
    pds = patient_dirs(args.root)
    if not pds:
        sys.exit(f"no patient folders under {args.root}")
    print(f"{len(pds)} patient(s)  target_counts={tc}  align={align}\n")
    print(f"{'patient':>8s} {'ED':>3s} {'ES':>3s} {'align°':>6s} {'ed_shape':>12s} "
          f"{'es_shape':>12s}  per-label counts")
    bad = []
    for pd in pds:
        try:
            ed, es, meta = load_patient(pd, target_counts=tc, align=align)
        except Exception as e:  # noqa: BLE001 - report the bad folder, keep going
            bad.append(pd.name)
            print(f"{pd.name:>8s}  !! SKIP  {type(e).__name__}: {e}")
            continue
        print(f"{meta['patient']:>8s} {meta['ed_frame']:>3d} {meta['es_frame']:>3d} "
              f"{str(meta['align_angle']):>6s} "
              f"{str(tuple(ed.shape)):>12s} {str(tuple(es.shape)):>12s}  "
              f"{meta['counts']}")
    if bad:
        print(f"\n{len(bad)} folder(s) failed to load: {bad}")
    print("\nPaste this back. Check: per-label counts IDENTICAL across all patients, "
          "ES frame not 0/last, align° in ~3-20 deg, and no SKIP lines.")


if __name__ == "__main__":
    _main()
