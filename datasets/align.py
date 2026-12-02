"""Rigidly rotate an MVD patient into the atlas's canonical orientation.

The atlas the model trained on is fully canonical (sample-to-sample rotation
spread ~0.5 deg), so the encoder has no rotation tolerance — yet the biv-me MVD
meshes sit in patient/scanner coordinates and vary by ~8-28 deg. Feeding them
unaligned would flag tilted-but-healthy hearts as OOD purely from pose. Rotation
is pose, not shape/motion, so removing it isolates the real disease signal (the
standard Procrustes step in statistical shape analysis).

We can't Kabsch MVD->atlas directly (different templates, no shared vertices), so
we use a label-aware **ICP** (iterative closest point): match each MVD point to the
nearest ATLAS point OF THE SAME label (LV->LV, RV->RV, EPI->EPI), solve the best
rotation, iterate. The rotation is recovered from ED and applied to BOTH ED and ES
about a shared centroid, so the ED->ES motion is preserved exactly.

Scoring: only rotation is applied here; the model's own centre + unit-scale
normalization handles position and size.
"""

from __future__ import annotations

import numpy as np
import torch

LABELS = (1.0, 2.0, 3.0)
_ATLAS_REF: tuple[np.ndarray, np.ndarray] | None = None  # cached canonical mean


def _kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rotation R (3x3) minimising ||P @ R.T - Q|| for corresponding rows."""
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def rotation_angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def atlas_reference() -> tuple[np.ndarray, np.ndarray]:
    """Canonical atlas MEAN shape (ED, all-zero PCA scores) as (xyz, labels).

    Cached — this is the fixed target orientation every patient is rotated into.
    """
    global _ATLAS_REF
    if _ATLAS_REF is None:
        from ukb import atlas
        from ukb.pointcloud import get_point_cloud

        from datasets.point_cloud_dataset import PointCloudDataset

        ds = PointCloudDataset("data/", length=1, seed=0, merge_rvfw=True)
        n_modes = ds._scores.shape[1]
        pts = atlas.generate_points(filename=ds._atlas_path, score=np.zeros(n_modes))
        coords, _, _ = get_point_cloud(pts.ED)
        xyz = coords[ds._structural_mask].astype(np.float32)
        _ATLAS_REF = (xyz, ds._structural_labels.astype(np.float32))
    return _ATLAS_REF


def icp_rotation(
    src_xyz: np.ndarray, src_lbl: np.ndarray,
    ref_xyz: np.ndarray, ref_lbl: np.ndarray,
    iters: int = 50, tol: float = 1e-3,
) -> np.ndarray:
    """Label-aware ICP rotation aligning ``src`` onto ``ref`` (both centred+unit
    internally; rotation is scale-invariant so it applies to the centred src)."""
    from scipy.spatial import cKDTree

    def unit(a: np.ndarray) -> np.ndarray:
        a = a - a.mean(0)
        return a / (np.abs(a).max() or 1.0)

    ref = unit(ref_xyz).astype(np.float64)
    cur = unit(src_xyz).astype(np.float64)
    trees = {l: cKDTree(ref[ref_lbl == l]) for l in LABELS if (ref_lbl == l).any()}
    ref_by = {l: ref[ref_lbl == l] for l in trees}

    R_total = np.eye(3)
    for _ in range(iters):
        Ps, Qs = [], []
        for l in trees:
            s = cur[src_lbl == l]
            if not len(s):
                continue
            _, idx = trees[l].query(s)
            Ps.append(s)
            Qs.append(ref_by[l][idx])
        R = _kabsch(np.concatenate(Ps), np.concatenate(Qs))
        cur = cur @ R.T
        R_total = R @ R_total
        if rotation_angle(R) < tol:
            break
    return R_total.astype(np.float32)


def align_to_atlas(ed: torch.Tensor, es: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Rotate an ED/ES ``(4, N)`` pair into the atlas frame.

    The rotation is estimated from ED and applied to both ED and ES about ED's
    centroid, preserving the ED->ES motion. Returns ``(ed_a, es_a, angle_deg)``.
    """
    ref_xyz, ref_lbl = atlas_reference()
    ed_xyz = ed[:3].T.numpy()
    R = icp_rotation(ed_xyz, ed[3].numpy(), ref_xyz, ref_lbl)
    c = ed_xyz.mean(0)

    def apply(t: torch.Tensor) -> torch.Tensor:
        xyz = t[:3].T.numpy()
        xyz_a = ((xyz - c) @ R.T + c).T.astype(np.float32)
        out = t.clone()
        out[:3] = torch.from_numpy(np.ascontiguousarray(xyz_a))
        return out

    return apply(ed), apply(es), rotation_angle(R)
