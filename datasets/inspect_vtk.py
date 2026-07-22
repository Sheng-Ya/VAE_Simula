"""Inspect the MVD VTK meshes so the Task 2 ingestion can be designed WITHOUT
anyone but you opening the patient data (see memory vtk-mvd-access-boundary).
YOU run this and paste back the printed report.

It answers the three unknowns needed to write the loader:
  1. STRUCTURES  — which anatomical surfaces exist (from the filenames), so we can
     map them onto our 3-label scheme {LV, RV(+free wall), EPI}.
  2. PHASES      — whether the trailing _000/_001/... index is just ED/ES (2 values)
     or a full time series (many), so we know how to pick the ED and ES frames.
  3. CORRESPONDENCE — whether every file of a given structure has the SAME point
     count (a necessary sign the meshes share a fixed template / vertex ordering,
     which decides how hard the point-sampling-to-match-the-atlas step is), plus
     whether a per-point/þer-cell region label array exists inside the files.

Two layers:
  * Filename scan + raw VTK header peek + point-count table -> pure Python, no deps.
  * Deep geometry parse (arrays, cell types, bounds) -> needs pyvista:
        uv pip install pyvista

Usage (any of):
    # whole patient folder (recommended first run):
    python datasets/inspect_vtk.py datasets/VTK_MVD/11
    # top folder: scans all filenames/counts + deep-parses the first patient:
    python datasets/inspect_vtk.py datasets/VTK_MVD
    # a single file:
    python datasets/inspect_vtk.py datasets/VTK_MVD/11/11_EPICARDIAL_000.vtk
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

# <patient>_<STRUCTURE>_<index>.vtk  — structure may contain underscores
# (e.g. LV_ENDOCARDIAL), so patient is non-greedy and the index is the trailing
# run of digits.
NAME_RE = re.compile(r"^(?P<patient>.+?)_(?P<structure>.+)_(?P<index>\d+)\.vtk$",
                     re.IGNORECASE)
POINTS_RE = re.compile(rb"POINTS\s+(\d+)")


def find_vtks(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.rglob("*.vtk"))


def parse_name(fname: str) -> tuple[str, str, str] | None:
    m = NAME_RE.match(fname)
    if not m:
        return None
    return m.group("patient"), m.group("structure"), m.group("index")


def raw_header(path: Path, max_lines: int = 12) -> list[str]:
    """Binary-safe peek at the first lines of a (possibly binary) VTK file.

    Legacy VTK files start with an ASCII header (version, title, ASCII/BINARY,
    DATASET type) even when the geometry that follows is binary.
    """
    with open(path, "rb") as fh:
        head = fh.read(4096)
    lines = head.split(b"\n")[:max_lines]
    return [ln.decode("utf-8", errors="replace").rstrip("\r") for ln in lines]


def quick_npoints(path: Path) -> int | None:
    """Read the ``POINTS <n>`` count from the ASCII header (no VTK lib needed)."""
    with open(path, "rb") as fh:
        head = fh.read(8192)
    m = POINTS_RE.search(head)
    return int(m.group(1)) if m else None


def filename_report(files: list[Path]) -> dict[str, list[Path]]:
    """Print the structures / phases / patients implied by the filenames.

    Returns a map ``structure -> representative file`` for the deep parse.
    """
    by_struct: dict[str, list[Path]] = defaultdict(list)
    by_patient: dict[str, set[str]] = defaultdict(set)
    idx_by_struct: dict[str, set[str]] = defaultdict(set)
    unparsed = []
    for f in files:
        parsed = parse_name(f.name)
        if not parsed:
            unparsed.append(f.name)
            continue
        patient, structure, index = parsed
        struct = structure.upper()
        by_struct[struct].append(f)
        by_patient[patient].add(struct)
        idx_by_struct[struct].add(index)

    print("=" * 70)
    print(f"FILENAME SCAN — {len(files)} .vtk file(s)")
    print("=" * 70)
    if unparsed:
        print(f"  [!] {len(unparsed)} name(s) didn't match <patient>_<STRUCT>_<idx>.vtk,"
              f" e.g. {unparsed[:3]}")

    patients = sorted({parse_name(f.name)[0] for f in files if parse_name(f.name)},
                      key=lambda s: (len(s), s))
    print(f"\nPatients ({len(patients)}): {patients}")

    print(f"\nStructures ({len(by_struct)}):")
    for struct in sorted(by_struct):
        idxs = sorted(idx_by_struct[struct], key=int)
        lo, hi = idxs[0], idxs[-1]
        n_pat = len({parse_name(f.name)[0] for f in by_struct[struct]})
        phase_hint = ("ED/ES (2 frames)" if len(idxs) == 2
                      else "single frame" if len(idxs) == 1
                      else f"time series ({len(idxs)} frames)")
        print(f"  {struct:20s} files={len(by_struct[struct]):4d}  patients={n_pat:3d}"
              f"  index {lo}..{hi}  -> {phase_hint}")

    # per-patient structure consistency (do all patients have the same set?)
    struct_sets = {frozenset(v) for v in by_patient.values()}
    if len(struct_sets) == 1:
        print("\n  All patients share the SAME structure set. ✓")
    else:
        print(f"\n  [!] Patients differ in which structures they have "
              f"({len(struct_sets)} distinct sets):")
        for pat in patients[:8]:
            print(f"      {pat}: {sorted(by_patient[pat])}")

    return {s: files_[0] for s, files_ in by_struct.items()}


def npoints_report(files: list[Path]) -> None:
    """Per-structure distinct point counts — the correspondence signal."""
    counts: dict[str, set[int]] = defaultdict(set)
    for f in files:
        parsed = parse_name(f.name)
        if not parsed:
            continue
        n = quick_npoints(f)
        if n is not None:
            counts[parsed[1].upper()].add(n)
    print("\n" + "=" * 70)
    print("POINT-COUNT CONSISTENCY (from the ASCII 'POINTS n' header)")
    print("=" * 70)
    for struct in sorted(counts):
        vals = sorted(counts[struct])
        verdict = ("CONSTANT -> fixed template / correspondence candidate ✓"
                   if len(vals) == 1 else f"VARIES across {len(vals)} values ✗")
        shown = vals if len(vals) <= 6 else vals[:3] + ["..."] + vals[-2:]
        print(f"  {struct:20s} point counts = {shown}   {verdict}")


def deep_parse(rep_files: dict[str, Path]) -> None:
    """Full geometry parse of one representative file per structure (pyvista)."""
    print("\n" + "=" * 70)
    print("DEEP GEOMETRY PARSE (pyvista)")
    print("=" * 70)
    try:
        import numpy as np
        import pyvista as pv
    except ImportError:
        print("  pyvista not installed — skipping. To enable:  uv pip install pyvista")
        return

    for struct, path in sorted(rep_files.items()):
        print(f"\n--- {struct}  ({path.name}) ---")
        try:
            m = pv.read(str(path))
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED to read: {exc}")
            continue
        print(f"  type={type(m).__name__}  n_points={m.n_points}  n_cells={m.n_cells}")
        b = m.bounds
        print(f"  bounds  x[{b[0]:.1f},{b[1]:.1f}] y[{b[2]:.1f},{b[3]:.1f}] "
              f"z[{b[4]:.1f},{b[5]:.1f}]  (span ~{max(b[1]-b[0], b[3]-b[2], b[5]-b[4]):.0f})")
        # cell/face composition
        try:
            if isinstance(m, pv.PolyData) and m.n_cells:
                fpc = m.faces  # [n0, i,j,k, n1, ...]
                first_n = int(fpc[0]) if len(fpc) else 0
                print(f"  cells: PolyData faces, first cell has {first_n} verts "
                      f"({'triangles' if first_n == 3 else 'mixed/other'})")
            elif m.n_cells:
                ctypes = np.unique(m.celltypes)
                print(f"  cells: celltype ids {ctypes.tolist()}")
        except Exception as exc:  # noqa: BLE001
            print(f"  (cell inspection skipped: {exc})")
        # data arrays — where a region/label field would live
        for scope, container in (("point_data", m.point_data),
                                 ("cell_data", m.cell_data),
                                 ("field_data", m.field_data)):
            keys = list(container.keys())
            print(f"  {scope}: {keys if keys else '(none)'}")
            for name in keys:
                arr = np.asarray(container[name])
                info = f"    - {name}: dtype={arr.dtype} shape={arr.shape}"
                if arr.size and np.issubdtype(arr.dtype, np.number):
                    info += f" range=[{arr.min():g},{arr.max():g}]"
                    uniq = np.unique(arr)
                    if uniq.size <= 20:
                        info += f" unique={uniq.tolist()}"
                print(info)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python datasets/inspect_vtk.py <file-or-folder>\n"
                 "e.g.   python datasets/inspect_vtk.py datasets/VTK_MVD/11")
    path = Path(sys.argv[1])
    if not path.exists():
        sys.exit(f"path not found: {path}")

    files = find_vtks(path)
    if not files:
        sys.exit(f"no .vtk files under {path}")

    print(f"Scanning {path}  ({len(files)} .vtk files)\n")

    # 1. raw header of the first file (dataset type / ASCII vs BINARY)
    print("=" * 70)
    print(f"RAW HEADER — {files[0].name}")
    print("=" * 70)
    for ln in raw_header(files[0]):
        print(f"  {ln}")

    # 2. filenames -> structures / phases / patients (returns reps for deep parse)
    reps = filename_report(files)

    # 3. point-count consistency (correspondence signal), lib-free
    npoints_report(files)

    # 4. deep geometry parse of one representative file per structure
    deep_parse(reps)

    print("\nDone. Paste this whole report back so the loader can be designed.")


if __name__ == "__main__":
    main()
