**Code Structure**

SSCP 2026: Biventricular Shape and Motion Modelling with a Point-Cloud VAE

|  |  |
| --- | --- |
| **Project** | Analyzing motion signatures in valvular heart disease using biventricular shape modelling" |
| **Prepared by** | Sheng-Ya Wang |
| **Date** | September 2026 |
| **Supervisors** | Giulia Monopoli, Molly Maleckar, Nickolas Forsch (supporting: Andrew McCulloch, Joakim Sundnes) — Simula Research Laboratory, Oslo University Hospital |
| **Code** | github.com/Sheng-Ya/VAE_Simula |

# 1. Repository layout

Everything needed to train, evaluate and apply the two production models is listed below. scripts/legacy/ holds the rest — 27 files that ran during the experiments, kept as the evidence record with a README explaining why each group was retired.

ukb-shape-vae/

├── train.py                    Trainer, training loop, experiment registry (main())

├── configs/train_config.py     TrainConfig: every hyper-parameter, documented

├── models/                     the VAE

│   ├── vae.py                  PointVAE: encode, reparameterise, decode, normalise

│   ├── encoder.py              PointNet-style encoder -> mu, logvar

│   ├── decoder.py              coarse MLP + FoldingNet stage, per-substructure budgets

│   ├── loss.py                 chamfer / DCD / density-weighted / EMD / KL / vae_loss

│   ├── schedules.py            LinearSchedule (alpha), CyclicalSchedule (beta)

│   └── blocks.py               shared ConvBlock

├── datasets/                   both cohorts

│   ├── point_cloud_dataset.py  synthetic healthy ED/ES from the UKBB atlas

│   ├── mvd_dataset.py          the disease loader: VTK -> aligned (4, N) ED/ES

│   ├── align.py                label-aware rigid ICP into the atlas frame

│   └── ...                     ED/ES detection, alignment QC, VTK inspection (§4)

├── scripts/                    15 current tools: analysis, scoring, figures (§5)

│   └── legacy/                 27 superseded files + a README saying why

├── utils/                      plotting helpers, split_by_substructure, TrainingHistory

├── tests/                      pytest suite, 200 tests

├── data/UKBRVLV.h5             the atlas            — NOT in git (§7)

├── datasets/VTK_MVD/           the disease meshes   — NOT in git (§7)

└── checkpoints/                runs and all output  — NOT in git (§7)

# 2. Reading order

To understand the model, read six files in this order.

- configs/train_config.py (148 lines) — every hyper-parameter with a docstring explaining why it has the value it has. Read this first; it is the index to everything else.
- datasets/point_cloud_dataset.py (373) — where the training data comes from, and what a sample is: (4, N), three coordinate channels in millimetres plus a substructure label, ED and ES coupled.
- models/vae.py (126) — the forward pass end to end, including the normalisation wrapper.
- models/encoder.py (88), then models/decoder.py (187) — note the int-versus-sequence handling of m, which is the source of the list-versus-tensor split between the old and current analysis scripts.
- models/loss.py (330) — read chamfer_distance and kl_divergence; the other three losses were tried and are not in production.
- train.py (600), starting at main() on line 480 — the experiment registry, the fastest way to see every configuration that was run and how they differ.

For the disease side, two further files hold the whole of Tasks 2, 4 and 5: datasets/mvd_dataset.py (244 lines) and scripts/ood_score.py (564).

# 3. The model and training

| **File** | **What it does** |
| --- | --- |
| train.py | Trainer: separate encoder and decoder learning rates, early stopping on validation reconstruction, checkpointing, TSV logging. The experiment registry lives in main() |
| configs/train_config.py | TrainConfig dataclass — every hyper-parameter, each with a docstring giving the reason for its value |
| models/vae.py | PointVAE: encode, reparameterise, decode. normalize=True centres and unit-scales the input and rescales the prediction back to millimetres, so the loss stays in mm². Call model(x), **never** model.encoder(x) — the normalisation lives in forward |
| models/encoder.py | PointNet-style: shared 1-D convolutions 4 → 256 (residual) → 1024, global max-pool, then mu and logvar heads. Order- and count-independent, so it accepts disease meshes whose point counts differ from the atlas |
| models/decoder.py | Latent → coarse patch centres → FoldingNet 4×4 dense stage. m as an int returns a stacked tensor; as a sequence it returns one tensor per substructure. Both production models return lists |
| models/loss.py | chamfer_distance (production), substructure_chamfer, density_aware_chamfer_distance, density_weighted_chamfer_distance, emd_loss, kl_divergence, vae_loss |
| models/schedules.py | LinearSchedule (alpha warm-up) and CyclicalSchedule (the beta sawtooth, cycle_steps = 25) |
| models/blocks.py, utils/ | Shared ConvBlock; plotting helpers, split_by_substructure, TrainingHistory |

## 3.1 The experiment registry

main() in train.py stores each training recipe as a set of overrides on a shared base configuration, selected by the VAE_EXPERIMENT environment variable so runs are reproducible without editing source. Five recipes remain; the default is the production reconstruction model, so a bare uv run train.py trains a model the pipeline uses.

| **VAE\_EXPERIMENT** | **beta** | **latent** | **Status** |
| --- | --- | --- | --- |
| chamfer_crisp | 0.01 | 32 | Four-label predecessor. Superseded — it cannot be applied to the three-label disease data. Kept for reference |
| chamfer_crisp_3label | 0.01 | 32 | **Production** — the reconstruction-error OOD channel. Default |
| chamfer_crisp_3label_b1 | 0.1 | 32 | **Production** — the latent-space OOD channel |
| chamfer_crisp_3label_b1_z48 | 0.1 | 48 | Latent-width sweep |
| chamfer_crisp_3label_b1_z64 | 0.1 | 64 | Latent-width sweep |

Each run writes checkpoints/\<timestamp>\_\<run_tag>/, holding losses.tsv (per-epoch train and validation reconstruction, KL, alpha and beta), best.pt and periodic checkpoint_epoch_*.pt. Every checkpoint stores its own configuration, which is how the analysis scripts know the label scheme, the point budgets and whether normalisation was on.

# 4. Data

| **File** | **What it does** |
| --- | --- |
| datasets/point_cloud_dataset.py | PointCloudDataset — samples atlas PCA scores and back-projects them into a coupled ED/ES pair, (4, N) each. merge_rvfw=True gives the three-label scheme that matches the disease meshes; cache=True precomputes the epoch in RAM with a parallel build |
| datasets/mvd_dataset.py | **The disease loader.** load_patient(dir, target_counts=ATLAS_COUNTS, align=True) and iter_patients(root) return aligned (4, N) ED and ES tensors plus metadata. ED is frame 0; ES is the minimum-LV-volume frame; alignment is on by default |
| datasets/align.py | Label-aware rigid ICP onto the cached atlas mean. The rotation is estimated from ED and applied to both phases about a shared centroid, so the motion between them is preserved |
| datasets/check_alignment.py | Per-patient rotation angle and nearest-neighbour residual before and after alignment; flags any case that does not improve. Run this whenever new patients arrive |
| datasets/detect_ed_es.py | ED and ES frame detection, and the template-consistency check across frames and patients |
| datasets/view_patient_frames.py | ES-frame verifier: per-frame LV volume curve, frame montage and an interactive slider |
| datasets/orient_check_patient.py | Before-and-after alignment overlay for one patient |
| datasets/inspect_vtk.py | Raw VTK structure: arrays, point counts, frame numbering |
| datasets/download_mvd_vtk.py | Google Drive downloader — in practice the cohort was fetched manually |

# 5. Analysis, scoring and figures

Fifteen scripts in scripts/, all run from the repository root.

| **Script** | **What it produces** |
| --- | --- |
| analyze_crisp_run.py | Per-substructure coverage and precision in millimetres, plus radial spread ratios and coverage percentiles. **The trustworthy metric** — every millimetre figure in the other two documents comes from here |
| plot_crisp_run.py | beetz_style.png, recon_honest.png, per_substructure.png, loss_curves.png and metrics.txt for one run, into a single folder. Reads the label scheme from the checkpoint |
| plot_losses_from_tsv.py | Regenerates loss_curves.png from a run's losses.tsv |
| plot_beta_kl_schedule.py | The cyclical beta sawtooth against logged val_kl, marking the epoch at which best.pt was selected |
| latent_activity.py | Active units, per-dimension KL, posterior standard deviations, participation ratio and effective dimensionality; compares several checkpoints; writes latent_activity.csv |
| plot_latent_activity_beetz.py | The same result rendered as Beetz et al. (2022) Figure 4 |
| plot_latent_traversal_beetz.py | Walks each latent dimension across ±3 SD with the others at the mean, decodes and renders |
| ood_score.py | **Tasks 4 and 5 end to end:** both OOD channels, the healthy reference and thresholds, cohort triage, the standardised phenotype score, ood_scores.csv, the cohort figures and one panel per patient. --self-test validates the pipeline on healthy pseudo-patients without touching patient data |
| rotation_sensitivity.py | Reconstruction error against a known pose offset — the evidence that the ICP step is load-bearing |
| plot_healthy_vs_diseased_recon.py | A healthy atlas heart and one patient, same model, same colour scale |
| plot_synthetic_hearts.py, plot_synthetic_hearts_mesh.py | Galleries of the training distribution, as point clouds and as surfaces |
| plot_pca_traversal_atlas.py | Linear PCA traversal of the atlas — the comparator for the learned latent traversal |
| plot_vae_loss_intuition.py | The two schematics for the loss terms; needs no data and no checkpoint |
| validate_vae.py | Inherited end-to-end loop: a short run on synthetic data confirming the loss decreases. Kept in scripts/ because the test suite imports it |

# 6. Running it

## 6.1 Environment

git clone https://github.com/Sheng-Ya/VAE_Simula

cd VAE_Simula

uv sync

Python 3.12 or newer, dependencies managed with uv. The atlas and the disease meshes are not in git and must be copied in separately (Section 7). On a Blackwell GPU (RTX 5090, sm_120) the committed cu126 PyTorch pin has no compatible kernels and fails with *no kernel image available*: change cu126 to cu128 in pyproject.toml, re-run uv sync, and keep the edit local with git update-index --skip-worktree pyproject.toml. Verify with a real GPU operation, not just torch.cuda.is_available().

## 6.2 Train

\# the production reconstruction model — the default recipe, 300 epochs

uv run python -u train.py

\# or name the recipe explicitly and pick a GPU

VAE_EXPERIMENT=chamfer_crisp_3label    CUDA_VISIBLE_DEVICES=0 uv run python -u train.py

VAE_EXPERIMENT=chamfer_crisp_3label_b1 CUDA_VISIBLE_DEVICES=1 uv run python -u train.py

A 300-epoch run takes a few hours on one RTX 5090 and two fit comfortably in parallel; run them under tmux on a shared machine. On an 8 GB laptop set batch_size=16.

## 6.3 Evaluate a run

.venv\\Scripts\\python.exe scripts\\analyze_crisp_run.py     \<run_dir>\\best.pt

.venv\\Scripts\\python.exe scripts\\plot_crisp_run.py        \<run_dir>\\best.pt \<out_dir>

.venv\\Scripts\\python.exe scripts\\plot_beta_kl_schedule.py \<run_dir>

## 6.4 Latent diagnostics

.venv\\Scripts\\python.exe scripts\\latent_activity.py           --ckpt \<run_dir>\\best.pt

.venv\\Scripts\\python.exe scripts\\plot_latent_traversal_beetz.py --ckpt \<run_dir>\\best.pt

latent_activity.py with no arguments defaults to the two production checkpoints; pass --ckpt once per checkpoint to compare several in one plot.

## 6.5 Score the disease cohort

.venv\\Scripts\\python.exe scripts\\ood_score.py --self-test

.venv\\Scripts\\python.exe scripts\\ood_score.py --mvd-root datasets\\VTK_MVD

Run the self-test first: it scores held-out healthy hearts as pseudo-patients and should put about 5 % of them beyond the 95th-percentile threshold, confirming the thresholds are calibrated before any patient data is read. The cohort run defaults to the two production checkpoints (--recon-ckpt, --latent-ckpt override), excludes patients 302, 173, and 203 by default (--keep-all, --exclude override), and writes ood_scores.csv, the cohort figures and one panel per patient into checkpoints/ood_results/.

## 6.6 Tests

uv run pytest tests/

# 7. What is not in git

| **Not in git** | **Where it is** | **Needed for** |
| --- | --- | --- |
| data/UKBRVLV.h5 | The ukb-atlas source, or an existing working copy | All training, and every healthy-reference computation |
| datasets/VTK_MVD/ | The supervisors' shared Drive folder; gitignored deliberately | Anything involving patients |
| checkpoints/ | The lab machine, reached over an sshfs mount | Every analysis and scoring script |
| The .pptx and the .docx deliverables | The repository root, edited by hand | — |
