# Example usage in Python

```python
from datasets.point_cloud_dataset import PointCloudDataset

ds = PointCloudDataset('data/', length=4, seed=0)
for i in range(len(ds)):
    ed, es = ds[i]
    print(f'[{i}] ed={tuple(ed.shape)} {ed.dtype}  es={tuple(es.shape)} {es.dtype}')
```