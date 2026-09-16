# Biventricular shape and motion modelling with a point-cloud VAE

A variational point-cloud autoencoder trained **only on healthy UK Biobank atlas hearts**
to learn normal end-diastole → end-systole (ED→ES) motion, then applied as a normative
benchmark to a mitral-valve-disease (MVD) cohort. Where the healthy model fails on a
diseased heart is itself the diagnostic signal.

SSCP 2026 project — *Analyzing motion signatures in valvular heart disease using
biventricular shape modelling*. Simula Research Laboratory / ProCardio Centre, Oslo
University Hospital. Forked from
[ComputationalPhysiology/ukb-shape-vae](https://github.com/ComputationalPhysiology/ukb-shape-vae).

## Status

| # | Task | Status |
|---|------|--------|
| 1 | Synthetic healthy BiV point clouds from the UKBB atlas | Complete |
| 2 | MVD point clouds from Oslo CMR (meshes supplied pre-fitted) | Complete |
| 3 | Train the healthy VAE: ED in → predict ES | Complete — two production models |
| 4 | Apply the healthy model to MVD: ED-GT-MVD → ES-SYN-MVD | Complete |
| 5 | Quantify OOD by latent deviation and reconstruction error | Complete |
| 6 | Relate the OOD metrics to clinical MAD/MVP characteristics | Not done — clinical CSV never linked |

Two production checkpoints, identical except for the KL weight:

| Recipe | β | Coverage / precision | Serves |
|--------|---|----------------------|--------|
| `chamfer_crisp_3label` | 0.01 | 1.94 mm / 1.99 mm | the reconstruction-error OOD channel |
| `chamfer_crisp_3label_b1` | 0.1 | 2.05 mm / 2.13 mm | the latent-space OOD channel |

Headline result: on the 21-patient working cohort, **21 of 21** are out of distribution on
reconstruction error and **0 of 21** on latent distance — the disease signature is in the
motion, not the resting shape.

## Documentation

Three documents in the repository root, written for someone who has never seen this code:

- **`Code_Structure.docx`** — repository layout, reading order, and every command needed to
  run the model. Start here.
- **`Theory_and_Final_Trained_Models.docx`** — background, VAE theory, the data, and the
  full chronological experiment record.
- **`Analysing the Diseased Cohort.docx`** — the OOD design, results and caveats.

## Installation

Python 3.12 or newer, dependencies managed with [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Sheng-Ya/VAE_Simula
cd VAE_Simula
uv sync
```

On a Blackwell GPU (RTX 5090, sm_120) the committed cu126 PyTorch pin has no compatible
kernels and fails with *no kernel image available*. Change `cu126` to `cu128` in
`pyproject.toml`, re-run `uv sync`, and keep the edit local with
`git update-index --skip-worktree pyproject.toml`. Verify with a real GPU operation, not
just `torch.cuda.is_available()`.

## Data

Neither dataset is in version control, and neither are the trained checkpoints.

| Not in git | Where it is | Needed for |
|---|---|---|
| `data/UKBRVLV.h5` | Fetched by [`ukb-atlas`](https://github.com/ComputationalPhysiology/ukb-atlas) | All training and every healthy reference |
| `datasets/VTK_MVD/` | The supervisors' shared Drive; gitignored deliberately | Anything involving patients |
| `checkpoints/` | The lab machine | Every analysis and scoring script |

Healthy shapes come from the UK Biobank biventricular atlas
(<https://www.cardiacatlas.org/biventricular-modes/>), generated through the `ukb-atlas`
package — please cite appropriately.

## Usage

### Train

```bash
# the production reconstruction model — the default recipe, 300 epochs
uv run python -u train.py

# or name the recipe explicitly and pick a GPU
VAE_EXPERIMENT=chamfer_crisp_3label    CUDA_VISIBLE_DEVICES=0 uv run python -u train.py
VAE_EXPERIMENT=chamfer_crisp_3label_b1 CUDA_VISIBLE_DEVICES=1 uv run python -u train.py
```

Each run writes `checkpoints/<timestamp>_<run_tag>/` holding `losses.tsv`, `best.pt` and
periodic `checkpoint_epoch_*.pt`. Every checkpoint stores its own configuration.

### Evaluate, and score the disease cohort

```bash
# reconstruction metrics and plots for one run
uv run scripts/analyze_crisp_run.py <run_dir>/best.pt
uv run scripts/plot_crisp_run.py    <run_dir>/best.pt <out_dir>

# latent diagnostics: active units, per-dimension KL, effective dimensionality
uv run scripts/latent_activity.py --ckpt <run_dir>/best.pt

# OOD scoring — validate on healthy pseudo-patients first, then score the cohort
uv run scripts/ood_score.py --self-test
uv run scripts/ood_score.py --mvd-root datasets/VTK_MVD
```

`scripts/` holds 15 current tools; `scripts/legacy/` holds the superseded ones, with a
README explaining why each group was retired. Nothing outside `legacy/` imports anything
inside it.

### Tests

```bash
uv run pytest tests/
```

200 tests. One fails on Windows because it assumes a POSIX `/tmp`.

## Dataset structure

A sample is a `(4, N)` tensor: three coordinate channels in millimetres plus a scalar
anatomical label. ED and ES are generated from the same PCA score vector, so they are
coupled and belong to the same virtual subject.

```python
from datasets.point_cloud_dataset import PointCloudDataset

ds = PointCloudDataset("data/", length=2, seed=0, merge_rvfw=True)
ed, es = ds[0]                      # ed: (4, 5660), es: (4, 5660)
```

| Label | Structure | Atlas points | After `merge_rvfw=True` |
|---|---|---|---|
| 1 | LV endocardium | 1500 | 1500 (LV) |
| 2 | RV endocardium | 1724 | 1802 (RV, including the free wall) |
| 3 | RV free wall | 78 | merged into label 2 |
| 4 | Epicardium | 2358 | 2358, relabelled 3 |

The disease meshes fold the RV free wall into the RV, so the production models use the
three-label scheme. Valve labels 5–8 are dropped, leaving ~5,660 structural points.

## Model

```python
import torch
from models import PointVAE

# the production configuration: per-substructure point budgets, unit-scale input
vae = PointVAE(n_points=5660, latent_dim=32, m=(94, 113, 147), normalize=True)
coarse, dense, mu, logvar = vae(torch.randn(2, 4, 5660))

# mu: (2, 32); dense: one tensor per substructure — 1504, 1808 and 2352 points
```

`m` as an int returns stacked `(B, S, m, 3)` tensors; as a sequence it returns one tensor
per substructure. With `normalize=True` the normalisation lives in `forward`, so always
call `model(x)` — calling `model.encoder(x)` feeds raw millimetre coordinates to weights
fitted on unit-scale inputs and silently returns wrong latents.

For the full objective (per-substructure Chamfer on coarse and dense, plus the annealed KL
term) see `Trainer._compute_loss` in `train.py`, which splits the target by label before
calling `models.vae_loss`.

## Repository structure

```
VAE_Simula/
├── train.py                        Trainer, training loop, experiment registry (main())
├── configs/train_config.py         TrainConfig: every hyper-parameter, documented
├── models/                         PointNet encoder, FoldingNet patch decoder, losses,
│                                   alpha/beta schedules
├── datasets/
│   ├── point_cloud_dataset.py      synthetic healthy ED/ES from the UKBB atlas
│   ├── mvd_dataset.py              the disease loader: VTK -> aligned (4, N) ED/ES
│   ├── align.py                    label-aware rigid ICP into the atlas frame
│   └── ...                         ED/ES detection, alignment QC, VTK inspection
├── scripts/                        15 current tools: analysis, scoring, figures
│   └── legacy/                     superseded files, kept as the evidence record
├── utils/                          plotting helpers, split_by_substructure, history
├── tests/                          pytest suite, 200 tests
├── pyproject.toml, uv.lock         dependencies
├── data/, datasets/VTK_MVD/, checkpoints/      not in git — see Data above
└── *.docx                          the three handover documents
```

## Next steps

- [x] RVLV point-cloud VAE training and generation using UKB atlas shapes
- [x] Out-of-distribution encoding–decoding with generation error quantification
- [ ] **Domain-shift control** — the healthy reference is synthetic atlas data while the
      cohort is real biv-me meshes, so part of the separation may be real-versus-synthetic
      rather than disease. Run real healthy biv-me cases through the same pipeline.
- [ ] **Task 6** — join `checkpoints/ood_results/ood_scores.csv` to the clinical
      MAD/MVP/arrhythmia data and test the associations.
- [ ] Re-score the z48/z64 checkpoints on OOD *separation* rather than healthy
      reconstruction.
- [ ] A correspondence-based per-point loss, which needs a decoder rewrite.
