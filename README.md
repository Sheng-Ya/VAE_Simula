# Cardiac shape generation using Variational Autoencoders

Encoder-decoder for point-cloud-based shape analysis trained on UK Biobank RVLV atlas data.

## Installation
This project requires Python 3.12 or newer. It uses `uv` for dependency management, but can also be installed via pip.

1. Clone the repository
```bash
git clone https://github.com/ComputationalPhysiology/ukb-shape-vae.git
```
2. Create a virtual environment and install dependencies
```bash
cd ukb-shape-vae
uv sync
```

## Data source
This repo uses biventricular shapes derived from the UK Biobank atlas of healthy volunteers (https://www.cardiacatlas.org/biventricular-modes/)

Shapes are generated using the [ukb-atlas package](https://github.com/ComputationalPhysiology/ukb-atlas). Please cite appropriately.

## Basic usage

### Training a VAE on UKB atlas shapes
To run the full training loop for the PointVAE model, you can run the standalone script directly from the command line:

```bash
uv run train.py
```

Alternatively, you can import into your own scripts:
```python
from train import Trainer, TrainConfig

cfg = TrainConfig(data_dir="data/", n_epochs=100)
trainer = Trainer(cfg)
trainer.train()
```

### Validation & Testing
You can run a short validation loop (defaulting to 500 Adam steps) on synthetic cardiac point cloud data to generate a loss and schedule plot:

```bash
uv run scripts/validate_vae.py
```

To run the unit and integration tests across datasets and models:

```bash
uv run pytest tests/
```

### Datasets
You can load and sample the point clouds using the `PointCloudDataset`:

```python
from datasets.point_cloud_dataset import PointCloudDataset

ds = PointCloudDataset('data/', length=4, seed=0)
for i in range(len(ds)):
    ed, es = ds[i]
    print(f'[{i}] ed={tuple(ed.shape)} {ed.dtype}  es={tuple(es.shape)} {es.dtype}')
```
#### _Dataset structure_

Point cloud data is structured as tensors of shape (4, N), where the first 3 channels correspond to the $`(x, y, z)`$ spatial coordinates and channel 3 holds the scalar anatomical region label:
- 1: Left Ventricle (LV)
- 2: Right Ventricle (RV)
- 3: Right Ventricular Free Wall (RVFW)
- 4: Epicardium (EPI)

### Model inference
Here is a smoke-test example of initializing the PointVAE model and computing the loss:

```python
import torch
from models import PointVAE, emd_loss, vae_loss

vae = PointVAE(n_points=5660, latent_dim=16, m=256)
x = torch.randn(2, 4, 5660)

dense, coarse, mu, logvar = vae(x)

# Ground-truth xyz from input, subsampled to 1024 for EMD
x_xyz = x[:, :3, :].permute(0, 2, 1)           # (2, 5660, 3)
idx = torch.randperm(5660)[:1024]
target_sub = x_xyz[:, idx, :]                  # (2, 1024, 3)
target_full = x_xyz                            # (2, 5660, 3)

# Chamfer (full target)
loss_chamfer = vae_loss(dense, target_full, mu, logvar, recon="chamfer")
```

### Visualization
Visualize a UKB atlas point cloud in 3D using matplotlib:

```bash
uv run scripts/legacy/plot_point_cloud.py
```

## Repository structure

```
ukb-shape-vae/
├── train.py                        # VAE model definitions and training
├── pyproject.toml                  # Project metadata and dependencies
|-- uv.lock                         # Lockfile for uv dependency management
├── datasets/
│   └── point_cloud_dataset.py      # Point cloud dataset loader
├── models/                         # PointNet-style encoder, patch decoder, and loss functions
├── configs/                        # Configuration files for training
├── utils/                          # Helper functions
├── scripts/
|   └── validate_vae.py             # Run a short validation loop on synthetic data
│   └── plot_point_cloud.py         # Visualise a UKB atlas point cloud
├── tests/                          # Pytest suite for dataset, encoder, decoder, and loops
```

## Planned development
- [x] RVLV point cloud VAE training and generation using UKB atlas shapes
- [ ] Implement latent space sampling for shape generation
- [ ] Implement out-of-distribution encoding-decoding with generation error quantification
- [ ] Add mesh-based VAE support
