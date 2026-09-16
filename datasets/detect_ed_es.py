"""Find ED/ES frames + confirm template consistency for the MVD VTK meshes,
WITHOUT me reading the patient data (memory vtk-mvd-access-boundary). YOU run it;
paste back the printed tables.

For each patient it computes the LV_ENDOCARDIAL cavity volume across every frame
and reports ED (max volume) and ES (min volume), cross-checked against a convex-
hull volume proxy (robust even if the endocardial surface is open at the valve
plane). The max-volume ED is an independent check on the frame-0 ED convention the
loader uses. It also confirms every structure has the SAME point count across ALL
patients, which is the observable signature of a shared biv-me template.

Orientation is NOT checked here. The loader aligns every case into the atlas frame
unconditionally (``align=True``), so there is no per-case decision to make; run
``datasets/check_alignment.py`` for the per-patient rotation angles and the
before/after residuals that verify the alignment worked.

Needs pyvista (mesh IO + volume) and scipy (convex hull):
    uv pip install pyvista scipy

Usage:
    python datasets/detect_ed_es.py datasets/VTK_MVD          # all patients
    python datasets/detect_ed_es.py datasets/VTK_MVD/11       # one patient
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

NAME_RE = re.compile(r"^(?P<patient>.+?)_(?P<structure>.+)_(?P<index>\d+)\.vtk$",
                     re.IGNORECASE)
POINTS_RE = re.compile(rb"POINTS\s+(\d+)")
LV = "LV_ENDOCARDIAL"
STRUCTS = ("LV_ENDOCARDIAL", "RV_ENDOCARDIAL", "EPICARDIAL")


def patient_dirs(root: Path) -> list[Path]:
    """Return the per-patient folders (or [root] if root itself holds .vtk files)."""
    if any(root.glob("*.vtk")):
        return [root]
    dirs = [d for d in root.iterdir() if d.is_dir() and any(d.glob("*.vtk"))]
    return sorted(dirs, key=lambda d: (len(d.name), d.name))


def frames(patient_dir: Path, structure: str) -> list[tuple[int, Path]]:
    """Sorted (index, path) for one structure's frames in a patient folder."""
    out = []
    for f in patient_dir.glob("*.vtk"):
        m = NAME_RE.match(f.name)
        if m and m.group("structure").upper() == structure:
            out.append((int(m.group("index")), f))
    return sorted(out)


def quick_npoints(path: Path) -> int | None:
    with open(path, "rb") as fh:
        m = POINTS_RE.search(fh.read(8192))
    return int(m.group(1)) if m else None


def _argmax(xs):
    return max(range(len(xs)), key=lambda k: xs[k])


def _argmin(xs):
    return min(range(len(xs)), key=lambda k: xs[k])


def _sparkline(vals: list[float]) -> str:
    bars = "▁▂▃▄▅▆▇█"
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return "".join(bars[min(7, int((v - lo) / rng * 7))] for v in vals)


def report_patient(pd: Path, pv, ConvexHull) -> dict | None:
    lv = frames(pd, LV)
    if not lv:
        print(f"[{pd.name}] no {LV} frames found")
        return None
    idxs = [i for i, _ in lv]
    raw, hull, open_edges = [], [], []
    for _, p in lv:
        m = pv.read(str(p))
        raw.append(abs(float(m.volume)))
        open_edges.append(int(m.n_open_edges))
        try:
            hull.append(float(ConvexHull(m.points).volume))
        except Exception:  # noqa: BLE001
            hull.append(float("nan"))

    ed_raw, es_raw = idxs[_argmax(raw)], idxs[_argmin(raw)]
    ed_hull, es_hull = idxs[_argmax(hull)], idxs[_argmin(hull)]
    closed = max(open_edges) == 0
    agree = ed_raw == ed_hull and es_raw == es_hull

    print(f"[{pd.name}] {len(lv)} LV frames  "
          f"closed={'yes' if closed else f'no (open edges up to {max(open_edges)})'}")
    print(f"    volume curve (frames {idxs[0]}..{idxs[-1]}): {_sparkline(raw)}")
    print(f"    ED (max vol): raw=frame {ed_raw:>2}   hull=frame {ed_hull:>2}")
    print(f"    ES (min vol): raw=frame {es_raw:>2}   hull=frame {es_hull:>2}   "
          f"{'AGREE, use these ✓' if agree else 'DISAGREE ✗ -> inspect curve'}")
    return dict(patient=pd.name, ed=ed_raw, es=es_raw, agree=agree, closed=closed)


def cross_patient_counts(pds: list[Path]) -> None:
    counts: dict[str, set[int]] = defaultdict(set)
    for pd in pds:
        for f in pd.glob("*.vtk"):
            m = NAME_RE.match(f.name)
            if not m:
                continue
            n = quick_npoints(f)
            if n is not None:
                counts[m.group("structure").upper()].add(n)
    print("\n" + "=" * 68)
    print(f"POINT COUNTS ACROSS {len(pds)} PATIENT(S)")
    print("=" * 68)
    for s in sorted(counts):
        vals = sorted(counts[s])
        verdict = ("IDENTICAL across all patients -> shared template ✓"
                   if len(vals) == 1 else f"VARIES: {vals} ✗")
        print(f"  {s:18s} {verdict}")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python datasets/detect_ed_es.py <VTK_MVD-or-patient-folder>")
    root = Path(sys.argv[1])
    if not root.exists():
        sys.exit(f"path not found: {root}")
    try:
        import pyvista as pv
        from scipy.spatial import ConvexHull
    except ImportError:
        sys.exit("needs pyvista + scipy:  uv pip install pyvista scipy")

    pds = patient_dirs(root)
    if not pds:
        sys.exit(f"no patient folders with .vtk files under {root}")

    print(f"{len(pds)} patient folder(s) under {root}\n")
    print("=" * 68)
    print("ED / ES DETECTION  (ED = max LV volume, ES = min LV volume)")
    print("=" * 68)
    results = [r for pd in pds if (r := report_patient(pd, pv, ConvexHull))]

    cross_patient_counts(pds)

    if results:
        disagree = [r["patient"] for r in results if not r["agree"]]
        print("\n" + "=" * 68)
        print(f"SUMMARY: {len(results)} patient(s).  "
              f"ED/ES raw-vs-hull agree for {len(results) - len(disagree)}.")
        if disagree:
            print(f"  Check these manually (curve may be noisy): {disagree}")
        print("Paste this whole report back.")


if __name__ == "__main__":
    main()
