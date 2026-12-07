# CLAUDE.md

Project orientation for Claude Code sessions in this repo. Deeper/evolving notes live in
the memory store (`~/.claude/projects/<this-dir>/memory/`, indexed by `MEMORY.md`).

## What this project is

SSCP 2026 project: **"Analyzing motion signatures in valvular heart disease using
biventricular shape modelling."** Advisors: Giulia Monopoli, Molly Maleckar, Nickolas
Forsch (supporting: Andrew McCulloch, Joakim Sundnes) — Simula / ProCardio Centre, Oslo
University Hospital. Full brief: the project PDF in the repo root and `Literature_Notes/`.

**Goal:** train a Variational Point Cloud Autoencoder (Point VAE) *only on healthy UK
Biobank (UKBB) atlas hearts* to learn the normal end-diastole→end-systole (ED→ES)
"pseudo-motion", then apply it as a normative benchmark to a mitral-valve-disease (MVD)
cohort (Mitral Annular Disjunction, MAD, + Mitral Valve Prolapse, MVP) from Oslo. Quantify
**out-of-distribution (OOD)** metrics — via (a) latent-space deviation and (b) ES
reconstruction error — and correlate them with clinical MAD/MVP / arrhythmia outcomes.

**Pipeline (brief's specific tasks):**
1. Generate synthetic healthy BiV point clouds (ED-GT, ES-GT) from the UKBB atlas. ✅ built
2. Use `biv-me` to derive MVD point clouds (ED-GT-MVD, ES-GT-MVD) from Oslo CMR. ⬜ not built
3. Train H-PC-VAE on healthy data: ED input → predict ES. ✅ built
4. Apply H-PC-VAE to MVD: ED-GT-MVD → ES-SYN-MVD. ⬜ not built
5. OOD metrics: latent-space + error(ES-SYN-MVD vs ES-GT-MVD). ⬜ not built
6. Correlate OOD metric(s) with clinical MAD/MVP CSV. ⬜ not built

**Deliverables / deadlines:** conference-style presentation **11 Aug 2026**, journal-style
report **end of Aug 2026**.

## Repo map

- `train.py` — `Trainer` + training loop (imports `TrainConfig`).
- `test.py` — eval: sanity baselines (no-motion ED=ES, static template) + reconstruction error/plots.
- `configs/train_config.py` — `TrainConfig` dataclass (all hyperparameters).
- `datasets/point_cloud_dataset.py` — `PointCloudDataset`: samples atlas PCA scores
  ~N(0, σ²) (σ=√EXPLAINED) → `ukb.atlas.generate_points` → coupled `(ed, es)` tensors,
  each `(4, N)` = x,y,z + region label {1=LV, 2=RV, 3=RVFW, 4=EPI}; valve labels 5–8 dropped; ~5660 pts.
- `models/` — `PointVAE` (vae.py) = PointNet encoder (encoder.py) + FoldingNet-style patch
  decoder (decoder.py); losses (loss.py: chamfer, density_aware_chamfer [default], emd,
  kl); α/β anneal schedules (schedules.py); shared ConvBlock (blocks.py).
- `utils/` — helpers.py (plotting, `split_by_substructure`), structures.py (`TrainingHistory`).
- `scripts/` — `latent_pca.py` (PCA + latent traversal), `avg_nearest_neighbor_distance.py`,
  `plot_point_cloud.py`, `validate_vae.py` (synthetic smoke loop).
- `data/UKBRVLV.h5` — UKBB biventricular atlas (Mauger et al. 2019). `checkpoints/` — training runs.
- `Literature_Notes/` — 6 key papers + `Meeting_Notes.txt`. See memory `literature.md`.

The model implements **Beetz et al. 2025** ("3D cardiac shape analysis with variational
point cloud autoencoders for MI prediction"). Clinical foundation: **Monopoli et al. FIMH
2025** (Oslo MAD/MVP cohort; ES LV shape mode M3 ↔ arrhythmia). This project extends a prior
PCA-based predecessor project (`StatisticalShapeModelingForArrhythmicRiskInMVD.pdf`, same
supervisors) by replacing linear PCA with the non-linear Point VAE.

## Environment & running

Common to all machines: Python ≥3.12, deps managed by **`uv`** (`uv sync`; venv at `.venv/`;
`python -m pip` is unavailable — use `uv pip ...`). Run things with `uv run ...`.
**Device:** `train.py:main()` reads `VAE_DEVICE` (default `auto`: CUDA, then MPS, then CPU).
macOS installs PyPI torch (MPS); Windows/Linux use the cu126 index (`pyproject.toml`).
Training run is chosen with `VAE_EXPERIMENT` (and `VAE_BETA` for the sweep).

**Mac (macOS, zsh terminal) — main dev machine.** Code editing, `uv run pytest tests/`,
short MPS smoke-test training runs before submitting to eX3, and all analysis/plotting/OOD
scripts on checkpoints copied back from eX3. Full training does not run here.

**eX3 (Simula HPC, Linux + Slurm) — real training.** Run from a terminal ssh session on the
eX3 login node; jobs go to a GPU node.
- Flow: push from the Mac → `git pull` on eX3 → `sbatch` → `scp` the run's `checkpoints/`
  directory back to the Mac for analysis.
- One-time setup on the login node (compute nodes may lack internet): install `uv`,
  `uv sync`, copy `data/UKBRVLV.h5` over. Jobs `source .venv/bin/activate` and run
  `python -u train.py`; logs go to `logs/`.
- `train_slurm.sh` — single run (`VAE_EXPERIMENT=... sbatch --export=ALL train_slurm.sh`).
  `train_sweep_slurm.sh` — β sweep as a Slurm array, then `uv run scripts/pick_sweep_beta.py`.
  `test_gpu_slurm.sh` — 10-min GPU/venv sanity check. Monitor with `squeue -u $USER`.
- Slurm scripts must keep `ulimit -v "$(ulimit -Hv)"`: eX3's 16 GB soft virtual-memory limit
  otherwise kills torch + CUDA with `MemoryError`.
- `train_gpu.pbs` is stale (PBS, not used).

**Windows 11 lab machine (PowerShell) — local CUDA GPU.** Interpreter is
`.venv\Scripts\python.exe`. The cu126 pin in `pyproject.toml` matches its NVIDIA driver
(566.07, max CUDA 12.7); don't bump to cu128 without a driver update.
## Known gotchas / current state

- **Open work and known issues: see `docs/PLAN.md`** (2026-11-24 review findings). Read it before
  changing data generation, training or OOD scoring. Some notes below are stale; PLAN.md lists which.
- `models/README.md` and `datasets/README.md` document an **old `vae_loss(..., recon=...)`
  API** that no longer matches `models/loss.py` — stale docs, ignore/fix.
- Beetz feeds ED+ES *concatenated* to reconstruct both; here it's intentionally **ED in →
  predict ES** so reconstruction error measures abnormal *motion*, not just static shape.
- Oslo MVD cohort is not yet normalised; previously normalized by scaling to patient height.

## Conventions

- Match the existing code's style (typed, `from __future__ import annotations`, dataclass
  config, NumPy-style docstrings). Tests in `tests/` (pytest). Don't introduce a new ML
  framework or rewrite the VAE without reason — it deliberately mirrors the Beetz architecture.
