"""Step through one patient's VTK frames to verify the ES (end-systole) pick.

The MVD loader picks **ES = argmin LV cavity volume** (``mvd_dataset._es_frame_pos``),
but the LV endocardial surface is OPEN at the valve plane, so that volume can be
unreliable and land on the wrong frame (e.g. mid-contraction). This tool shows you
every frame and the pick, four ways:

  1. a printed per-frame LV volume table (raw + convex-hull), ED/ES marked;
  2. ``<patient>_volume_curve.png`` - raw & hull LV volume vs frame, ED/ES marked.
     If raw & hull DISAGREE, or the minimum sits mid-contraction, the pick is suspect.
  3. ``<patient>_frame_montage.png`` - every frame rendered (LV + RV + EPI) on a
     SHARED scale, so you can watch the chambers contract and see which is smallest;
  4. an INTERACTIVE slider viewer (default) - drag through the frames in 3D.

It reuses the loader's own ``_es_frame_pos`` so the "ES (detected)" frame shown here
is exactly the one the pipeline used.

Data access: this reads the VTK (patient data), so YOU run it (memory
vtk-mvd-access-boundary). Share the two PNGs / the table if you want a second look.
If the ES is wrong, tell me the correct frame index and I'll add a per-patient
manual-ES override to the loader.

    uv pip install pyvista scipy matplotlib   # already in the venv
    python datasets/view_patient_frames.py datasets/VTK_MVD/302
    python datasets/view_patient_frames.py datasets/VTK_MVD/302 --no-interactive
"""

from __future__ import annotations

import argparse
import sys
from math import ceil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.mvd_dataset import STRUCT_TO_LABEL, _es_frame_pos, _frames  # noqa: E402

# structure -> (colour, opacity) for rendering; EPI translucent so the chambers show
STRUCT_STYLE = {
    "LV_ENDOCARDIAL": ("purple", 1.0),
    "RV_ENDOCARDIAL": ("crimson", 1.0),
    "EPICARDIAL": ("forestgreen", 0.25),
}
ELEV, AZIM = 8, -88


def frame_table(patient_dir: Path):
    """(structure -> sorted [(idx, path)]) for a patient; error if any is missing."""
    by_struct = {s: _frames(patient_dir, s) for s in STRUCT_TO_LABEL}
    missing = [s for s, fr in by_struct.items() if not fr]
    if missing:
        raise SystemExit(f"{patient_dir.name}: missing structures {missing}")
    return by_struct


def lv_volumes(lv_frames, pv):
    """Per-frame LV: (indices, raw |volume|, convex-hull volume, open-edge count)."""
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        ConvexHull = None
    idxs, raw, hull, open_edges = [], [], [], []
    for i, p in lv_frames:
        m = pv.read(str(p))
        idxs.append(i)
        raw.append(abs(float(m.volume)))
        open_edges.append(int(m.n_open_edges))
        if ConvexHull is not None:
            try:
                hull.append(float(ConvexHull(m.points).volume))
            except Exception:  # noqa: BLE001
                hull.append(float("nan"))
        else:
            hull.append(float("nan"))
    return idxs, raw, hull, open_edges


def _argmin(xs):
    return min(range(len(xs)), key=lambda k: xs[k])


def _argmax(xs):
    return max(range(len(xs)), key=lambda k: xs[k])


def print_table(pid, idxs, raw, hull, open_edges, ed_pos, es_pos):
    hull_ok = not all(v != v for v in hull)  # not all NaN
    es_hull = _argmin(hull) if hull_ok else None
    print(f"\n[{pid}]  {len(idxs)} frames   "
          f"open valve-plane edges up to {max(open_edges)} (endo is open -> raw "
          f"volume approximate)")
    print(f"{'pos':>3s} {'frame':>5s} {'rawVol':>12s} {'hullVol':>12s}   mark")
    for k, i in enumerate(idxs):
        mark = []
        if k == ed_pos:
            mark.append("ED")
        if k == es_pos:
            mark.append("ES(raw,used)")
        if es_hull is not None and k == es_hull and es_hull != es_pos:
            mark.append("ES(hull)")
        h = f"{hull[k]:12.0f}" if hull[k] == hull[k] else f"{'n/a':>12s}"
        print(f"{k:>3d} {i:>5d} {raw[k]:12.0f} {h}   {'  '.join(mark)}")
    if es_hull is not None and es_hull != es_pos:
        print(f"  ** raw ES (pos {es_pos}) and hull ES (pos {es_hull}) DISAGREE -> "
              f"the pick is suspect; eyeball the montage/viewer. **")
    else:
        print("  raw and hull ES agree (or hull unavailable)." if es_hull is not None
              else "  (scipy not installed -> no hull cross-check)")


def plot_volume_curve(pid, idxs, raw, hull, ed_pos, es_pos, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    raw = np.array(raw)
    hull = np.array(hull)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(idxs, raw / raw.max(), "-o", color="tab:blue", label="raw |volume| (used)")
    if not np.all(np.isnan(hull)):
        ax.plot(idxs, hull / np.nanmax(hull), "-s", color="tab:gray",
                alpha=0.8, label="convex-hull volume")
        ax.plot(idxs[_argmin(hull)], (hull / np.nanmax(hull))[_argmin(hull)],
                "v", color="black", ms=13, label="hull ES (min)")
    ax.axvline(idxs[ed_pos], color="tab:green", ls="--", label=f"ED (frame {idxs[ed_pos]})")
    ax.axvline(idxs[es_pos], color="tab:red", ls="--",
               label=f"ES detected (frame {idxs[es_pos]})")
    ax.plot(idxs[es_pos], (raw / raw.max())[es_pos], "*", color="tab:red", ms=16)
    ax.set_xlabel("frame index")
    ax.set_ylabel("LV volume (normalised to each curve's max)")
    ax.set_title(f"{pid}: LV cavity volume across the cycle\n"
                 "ES should be the clear global minimum")
    ax.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close(fig)
    print(f"saved {out}")


def plot_montage(pid, by_struct, idxs, ed_pos, es_pos, out: Path, pv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    pts = {s: [np.asarray(pv.read(str(p)).points, float) for _, p in fr]
           for s, fr in by_struct.items()}
    allp = np.concatenate([np.concatenate(v) for v in pts.values()])
    c = allp.mean(0)
    r = np.abs(allp - c).max() * 1.05  # shared scale so contraction is visible

    n = len(idxs)
    ncols = min(6, n)
    nrows = ceil(n / ncols)
    fig = plt.figure(figsize=(2.7 * ncols, 2.7 * nrows))
    for k in range(n):
        ax = fig.add_subplot(nrows, ncols, k + 1, projection="3d")
        for s, (col, al) in STRUCT_STYLE.items():
            P = pts[s][k] - c
            ax.scatter(*P.T, s=1, c=col, alpha=al, edgecolors="none")
        ax.view_init(elev=ELEV, azim=AZIM)
        ax.set_box_aspect((1, 1, 1))
        for lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            lim(-r, r)
        ax.set_axis_off()
        tag = "  ED" if k == ed_pos else ("  ES?" if k == es_pos else "")
        colour = "green" if k == ed_pos else ("red" if k == es_pos else "black")
        ax.set_title(f"frame {idxs[k]}{tag}", color=colour, fontsize=9)
    fig.suptitle(f"{pid}: every frame on a shared scale (LV purple / RV crimson / "
                 f"EPI green).  ED=green title, detected ES=red title.", fontsize=12)
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"saved {out}")


def interactive(pid, by_struct, idxs, ed_pos, es_pos, pv):
    meshes = {s: [pv.read(str(p)) for _, p in fr] for s, fr in by_struct.items()}
    pl = pv.Plotter()
    pl.set_background("white")
    actors: list = []

    def label(i):
        tags = []
        if i == ed_pos:
            tags.append("ED")
        if i == es_pos:
            tags.append("ES (detected)")
        suffix = f"   <{', '.join(tags)}>" if tags else ""
        return f"{pid}   frame index {idxs[i]}   ({i + 1}/{len(idxs)}){suffix}"

    def show(i):
        for a in actors:
            pl.remove_actor(a)
        actors.clear()
        for s, (col, al) in STRUCT_STYLE.items():
            actors.append(pl.add_mesh(meshes[s][i], color=col, opacity=al,
                                      show_edges=False))
        pl.add_text(label(i), name="lbl", font_size=11, color="black")

    def cb(value):
        show(int(round(value)))

    show(0)
    pl.add_slider_widget(cb, [0, len(idxs) - 1], value=0, title="frame",
                         fmt="%.0f", style="modern")
    pl.add_text("drag the slider to scrub frames; close the window to exit",
                position="lower_left", font_size=8, color="gray", name="hint")
    print("opening interactive viewer — drag the slider, close the window when done ...")
    pl.show()


def main():
    ap = argparse.ArgumentParser(description="Step through a patient's VTK frames.")
    ap.add_argument("patient_dir", help="e.g. datasets/VTK_MVD/302")
    ap.add_argument("--no-interactive", action="store_true",
                    help="only write the PNGs + table (skip the 3D slider window)")
    ap.add_argument("--out-dir", default=None,
                    help="where to write the PNGs (default: the patient folder)")
    args = ap.parse_args()

    pd = Path(args.patient_dir)
    if not pd.exists():
        sys.exit(f"path not found: {pd}")
    try:
        import pyvista as pv
    except ImportError:
        sys.exit("needs pyvista:  uv pip install pyvista")

    pid = pd.name
    by_struct = frame_table(pd)
    lv = by_struct["LV_ENDOCARDIAL"]
    idxs, raw, hull, open_edges = lv_volumes(lv, pv)
    ed_pos = 0                       # frame 0 = ED (acquisition convention)
    es_pos = _es_frame_pos(lv, pv)   # exactly what the loader uses

    print_table(pid, idxs, raw, hull, open_edges, ed_pos, es_pos)

    out_dir = Path(args.out_dir) if args.out_dir else pd
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_volume_curve(pid, idxs, raw, hull, ed_pos, es_pos,
                      out_dir / f"{pid}_volume_curve.png")
    plot_montage(pid, by_struct, idxs, ed_pos, es_pos,
                 out_dir / f"{pid}_frame_montage.png", pv)

    print(f"\nED = frame {idxs[ed_pos]} (pos {ed_pos});  "
          f"detected ES = frame {idxs[es_pos]} (pos {es_pos}).")
    if not args.no_interactive:
        interactive(pid, by_struct, idxs, ed_pos, es_pos, pv)
    print("\nIf the detected ES looks wrong, tell me the correct FRAME INDEX and I'll "
          "add a per-patient manual-ES override to the loader.")


if __name__ == "__main__":
    main()
