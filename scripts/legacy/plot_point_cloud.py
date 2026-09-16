import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from ukb import atlas
from ukb.pointcloud import get_point_cloud

atlas_path = atlas.download_atlas(Path("data/"), all=False)
scores = np.array([-2.0, 2.0, 2.0, 0.5, 1.0], dtype=np.float32)
pts = atlas.generate_points(filename=atlas_path, score=scores)
points, labels, label_names = get_point_cloud(pts.ED)

unique_labels = np.unique(labels)
subset_label_names = ["LV", "RV", "EPI", "MV", "AV", "TV", "PV"]
subset_labels = [k for k, v in label_names.items() if v in subset_label_names]
colors = plt.colormaps["tab10"](np.linspace(0, 1, len(subset_labels)))

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

for color, label in zip(colors, subset_labels):
    mask = labels == label
    ax.scatter(
        points[mask, 0],
        points[mask, 1],
        points[mask, 2],
        s=1,
        color=color,
        label=label_names[label],
    )

ax.legend(markerscale=6, loc="upper left")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("UK Biobank atlas — ED point cloud")
plt.tight_layout()
plt.show()
