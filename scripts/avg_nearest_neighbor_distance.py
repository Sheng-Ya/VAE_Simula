"""Compute the average nearest-neighbor distance on an ED shape from the UKB atlas."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ukb import atlas
from ukb.pointcloud import get_point_cloud

# Structural region labels (LV=1, RV=2, RVFW=3, EPI=4); valve labels 5-8 are excluded.
STRUCTURAL_LABELS = {1, 2, 3, 4}


def load_ed_shape(data_dir: Path | str, score: np.ndarray | None = None) -> np.ndarray:
    """Load the structural (non-valve) ED point cloud from the UKB atlas.

    Args:
        data_dir: Directory containing (or to download) the atlas file.
        score: Optional PCA score vector. If ``None``, the mean shape (all zeros)
            is used.

    Returns:
        ``(N, 3)`` array of xyz coordinates for structural points only.
    """
    data_dir = Path(data_dir)
    atlas_path = atlas.download_atlas(data_dir, all=False)

    if score is None:
        # Determine number of modes from the atlas file.
        import h5py

        with h5py.File(atlas_path, "r") as f:
            n_modes = len(f["EXPLAINED"][0])
        score = np.zeros(n_modes, dtype=np.float32)

    pts = atlas.generate_points(filename=atlas_path, score=score)
    points, labels, _ = get_point_cloud(pts.ED)

    mask = np.isin(labels, list(STRUCTURAL_LABELS))
    return points[mask]


def avg_nearest_neighbor_distance(points: np.ndarray) -> float:
    """Compute the average distance from each point to its nearest neighbour.

    Args:
        points: ``(N, 3)`` array of xyz coordinates.

    Returns:
        Mean nearest-neighbour Euclidean distance across all points.
    """
    tree = cKDTree(points)
    # query returns (distance, index); distance to self is 0 so we ask for k=2
    # and take the second-nearest (index 1), which is the nearest *other* point.
    distances, _ = tree.query(points, k=2)
    # Skip the first column (self-distance = 0)
    return float(np.mean(distances[:, 1]))


def main():
    data_dir = Path("data/")
    score = np.array([-2.0, 2.0, 2.0, 0.5, 1.0], dtype=np.float32)

    print("Loading ED shape from UKB atlas ...")
    points = load_ed_shape(data_dir, score=score)
    print(f"  Structural points: {points.shape[0]}")

    avg_dist = avg_nearest_neighbor_distance(points)
    print(f"  Average nearest-neighbour distance: {avg_dist:.6f}")


if __name__ == "__main__":
    main()
