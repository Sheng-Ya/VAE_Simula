# PLAN: fixes from the November 2026 code and methodology review

The items below come from three read-only reviews run on **2026-11-24** against commit `0f48ce0`:
- a code audit (ponytail-audit);
- a methodology review (research-integrity);
- an architecture survey.

`F1`–`F11` refer to the methodology review's numbering. The full reports are outside the repo, at
`~/Library/Application Support/Claude/side-session-notes/local_8cfb4e85-fe2a-482d-8f5c-73a0624ca209/`.
Line numbers are as of `0f48ce0`.

Status: `[ ]` open · `[x]` done · `[-]` dropped (say why)

**Goal (agreed 2026-11-27):** the supervisors will carry the project forward with larger patient
numbers, aiming for publication. These fixes make the codebase and the method sound enough for
that. Terms are defined in [`CONTEXT.md`](../CONTEXT.md).

**Bottom line:** the model code follows Beetz closely enough. The problems are in the training data,
how the OOD cut-offs are set, and the evaluation. Treat no current OOD result (24/24 OOD,
"motion-vs-shape dissociation", 1.94 mm floor, 2.75 mm p95) as valid until step 4 is done.

---

## Decisions needed (supervisors)

These block steps below. Record the decision and the date here when made.

- [x] **D1. Where do real healthy controls come from?** *Decided 2026-11-27:* a **healthy control
  cohort** of about 85 cases is being collected, from a different centre than the MVD cohort. They
  go through the same biv-me pipeline. Training stays on synthetic healthy hearts (option A), since
  there aren't enough real healthy cases to train on.
  - [ ] Still open: the scanner vendor, model and field strength at both centres.
- [x] **D2. Which rule excludes patients?** *Decided 2026-11-27:* a **QC exclusion** rule fixed
  before any VAE scoring, based on biv-me residuals and fit flags. biv-me is being re-run with
  logging now. Patient 203 (an exact duplicate) is still dropped. Patients 173 and 302 are kept
  unless the QC rule removes them (F5).
- [x] **D3 decided 2026-11-27:** the latent stays scale-free. Each heart is normalised by its RMS
  radius instead of its farthest point. Atlas-derived training data has no height, so size is
  reported separately as a covariate.

  The original question, for reference:
- [ ] **D3. Should heart size reach the latent?** Today each heart is normalised by its own
  farthest point, so the latent can't see dilation (F4). Options:
  - add `log(scale)` as an input;
  - normalise by one fixed scale for the whole cohort;
  - normalise by patient height, as the supervisors planned.

  Must be decided before the retrain in step 3.
- [x] **D4 decided 2026-11-30 (proposed; the supervisors are to confirm):** the primary analysis is
  global ES prediction error against the arrhythmic outcome as defined in Monopoli 2025, within the
  MVD cohort. Secondary measures are latent distance and the ES prediction error for each region,
  with a multiple-comparison correction.

  The original question, for reference:
- [ ] **D4. What are the primary OOD score and the primary clinical outcome?** Fix one of each
  before step 6, with about 21 patients (F10).
- [~] **D5 partly decided 2026-11-27:** use the clinically annotated ED/ES frames, for both cohorts.
  Before using them, check them for ES disagreement between the long-axis (LAX) and short-axis (SAX)
  views. *Rule (2026-11-30):* use the SAX annotation, and flag the subject as a QC exclusion
  candidate if LAX and SAX differ by more than one frame.

  The original question, for reference:
- [ ] **D5. How are the MVD ED/ES frames defined?** `mvd_dataset.py:153` takes ED as frame 0, and
  `:75-82` takes ES as the smallest `abs(volume)` of an *open* surface. `detect_ed_es.py:146` uses
  max LV volume for ED. Choose one definition. Blocks step 5.

---

## Open research questions (to explore separately; not settled here)

On the atlas, ES is an exact linear function of ED (F2). Training data stays synthetic for now, so
these questions decide whether the VAE is worth doing at all:

- **R1.** Is there value in learning ED→ES from the atlas, when a linear least-squares map
  reproduces it exactly?
- **R2.** Does the VAE's latent space just encode that linear map (the PCA scores, up to a
  transform), or does it learn anything beyond it?
- **R3.** On the healthy control cohort, does the VAE predict ES better than the linear PCA
  predictor? If not, the linear predictor is the simpler and more defensible normative model.

---

**Decisions from 2026-11-27:**
- **Gate:** R1–R3 gate steps 4–6. After step 1, do a cheap retrain and run the R2 probe (regress
  the latent onto the atlas PCA scores). Then compare against the linear predictor on the healthy
  control cohort. Continue only if the VAE wins.
- **Primary analysis:** an association *within* the MVD cohort, between an OOD score and the
  clinical outcome. Comparing controls with patients is descriptive only, because the controls
  come from another centre. See
  [decision 0001](decisions/0001-within-cohort-primary-analysis.md).
- **One model:** a single model with one β serves both ES prediction error and latent distance.

**Decisions from 2026-11-30:**
- **Shared template:** the MVD cohort and the healthy control cohort are loaded as biv-me's 5,810
  model nodes, the same template as the atlas, instead of the VTK surface exports. That removes ICP
  and the random downsampling in favour of rigid Procrustes on corresponding nodes, and lets the
  linear PCA predictor run on real data.
  - [ ] Check first: on the mean shape, the node order and labels of biv-me's template must
    reproduce the atlas labels. If the check fails, keep the VTK route and revisit R3's baseline.
- **Size covariates:** report both LV EDV from the closed biv-me fit, indexed to BSA (used in the
  clinical analysis), and the RMS-radius normalisation scale (to check that the OOD scores don't
  depend on size).
- **Gate criterion (R2 probe):** fit a linear regression from the atlas PCA scores to the VAE
  latent on synthetic data. R² > 0.95 means the latent is a linear transform of the scores.
  *Refined 2026-11-30:* stop only if the probe says "linear" **and** the VAE has no advantage over
  the linear PCA predictor on the healthy control cohort. Advantage means at least 10% lower
  median ES prediction error, with a paired Wilcoxon test p < 0.05.
- **Choosing β:** sweep β ∈ {0.01, 0.05, 0.1, 0.2}, using synthetic validation data only (never
  the healthy control cohort). Take the largest β whose ES prediction error is within +10% of the
  best.

## Steps, in order

Scope (agreed 2026-11-27): do the science fixes, plus only the cleanup they pass through
(`load_trained`, config validation, a single atlas path, removing the `T:/` defaults, fixing the
stale docs). The rest of the cleanup backlog comes later.

### 1. Fix how the training data is sampled (F1): blocks everything after it
*Confirmed 2026-11-27: this was a mistake, not a design choice.*

- [x] *Done 2026-12-02; uncommitted. Synthetic hearts now give LV EDV 99–195 mL and EF 45–62%
  (5th–95th percentile, n=150).* Sample PCA scores from `N(0, 1)`: drop `* self._stds` at
  `datasets/point_cloud_dataset.py:167`, and `_stds` at `:199-200`.
  - *Checked 2026-11-24:* `EXPLAINED` sums to 99.1. `EXPLAINED/LATENT` is a constant 2.6e-4, so
    EXPLAINED is percent of variance.
  - ukb-atlas 1.3.1 `compute_S` already scales by √LATENT.
  - The current setting gives hearts with LV EDV from 6 to 556 mL, and 1% with negative EF.
- [x] *Done 2026-12-02:* `TestScoreSampling` in `tests/test_dataset.py` checks that each mode's
  scores have SD ≈ 1, and that a score of 1 equals the library's own +1 SD shape. A failure
  control confirmed it fails under the old scaling.

  The original item, for reference:
- [ ] Add a test that fails if the generated distribution is wrong. Either:
  - the per-mode SD of samples projected back onto `COEFF` ≈ √LATENT; or
  - the LV EDV of 100 samples falls in a physiological band.
- [x] *Pinned 2026-12-02* to `ukb-atlas>=1.3.1,<1.4` in `pyproject.toml`. *2026-12-04:* every
  checkpoint now stores `ukb_atlas_version`.

  The original item, for reference:
- [ ] Pin the ukb-atlas version and write it into the checkpoint config. Older and newer versions
  scale the scores differently.
- [x] *Done 2026-12-07:* downsampling with `n_points` now uses one index set for ED and ES
  (tested). It drew a different random subset for each before.
- [ ] Add `TrainConfig.__post_init__` to check that `merge_rvfw`, `substructure_labels` and
  `m_per_sub` agree. Today a mismatch silently trains a dead head or crashes late
  (`models/decoder.py:42,63-67`, `train.py:321-328`).

### 2. Fix the training loop before retraining
- [x] *Done 2026-12-04, and only once the warm-ups are over.* Step `ReduceLROnPlateau` on
  `val_recon`, not `val_loss`. `val_loss` includes the cycling β·KL
  term (`train.py:275`).
- [x] *Done 2026-12-04 via `beta_schedule="linear"`: best.pt waits for both warm-ups.* Only let
  `best.pt` be chosen at β = β_max, or use a constant β after warm-up
  (`train.py:259-271`). Today it favours the least-regularised epoch.
- [ ] Rename the schedule fields `*_steps` → `*_epochs`. They are stepped once per epoch
  (`train.py:228,342`).
- [x] *Done 2026-12-04.* Give the run folder a name with seconds in it, so two runs in the same minute can't share a
  folder (`train.py:79-83`).

### Retraining setup (agreed 2026-12-02)
Order: environment and MPS speed test → RMS-radius normalisation (D3), the step 2 fixes and
`TrainConfig` validation → β sweep → full run at the chosen β → R2 probe.

- [x] **Environment:** give the torch/torchvision cu126 sources a marker,
  `sys_platform != 'darwin'`, so macOS installs PyPI torch with MPS. Then run `uv lock` and
  `uv sync`, and add `pytest` to the dev group.
- [x] **Device:** add a `VAE_DEVICE` environment variable, defaulting to `auto` (CUDA, then MPS,
  then CPU), next to `VAE_EXPERIMENT`. Train on MPS on the M4 Pro.
- [x] **MPS speed test:** 1–2 epochs. If the sweep would take too long on MPS, run it on an HPC
  cluster instead; that is a separate setup task, done later. Result: 502 s/epoch at 32,768
  samples, batch 64 (875 ms/step; the Chamfer loss's B×P×Q matrices were most of it).
- [x] **Chamfer speed-up (exact):** the nearest-neighbour search now runs without autograd, and
  distances are recomputed on the matched pairs. Same loss and gradient (tested against the dense
  `min`), 629 ms/step (about 5.4 min/epoch at 32k), memory about 22 GB instead of 31.6 GB.
  Targets are extracted with one index per batch.
- [x] **`chamfer_sample` (opt-in, off by default):** each training Chamfer direction averages a
  random subset of its own points and still searches the full opposite cloud. That is unbiased:
  subsampling the target alone overstated the loss by 120% in the test. Validation stays exact.
  At 512 it gives 493 ms/step (4.2 min/epoch), 1,024 barely helps (595 ms). Not used unless the
  sweep becomes too slow.
- [x] **Data:** 32,768 cached samples, split 90/10 into train and validation (done in the
  `atlas_*` experiments). *Done 2026-12-07:* the fixed test set is `TEST_SEED`/`TEST_LENGTH`
  (2,048) in `datasets/point_cloud_dataset.py`, used only for the final numbers and the R2 probe.
  `scripts/eval_baselines.py` now scores on it (`--n-test` removed); the run in progress on eX3
  still used the old 1,024 hearts drawn with seed 12345.
- [x] *Done 2026-12-04:* `beta_schedule` and `beta_warmup` in `TrainConfig`; `TrainConfig` also
  rejects label and budget counts that don't match `merge_rvfw`. RMS-radius normalisation (D3) is
  in `models/vae.py`, so checkpoints from before 2026-12-04 no longer load correctly (they were
  trained on the σ bug anyway).
- [x] **β schedule:** make it a setting, with a choice of cyclical or linear warm-up then constant.
  Atlas training uses linear warm-up: 0→β over about 15 epochs at 32k samples (about 7.7k steps,
  the old 30 epochs at 16k), then constant, and `best.pt` is chosen only after the warm-up. The α
  warm-up becomes about 10 epochs (about 5k steps, as in the old runs).
- [ ] **Run length by steps, not epochs (agreed 2026-12-02):** a full run must finish in hours.
  The synthetic data has no limit, so an epoch is only a sample count. The old 16k-sample runs
  were within 5% of their final val_recon at about 26k steps and flat after about 38k steps.
  - **How to run (2026-12-04):** on eX3, `sbatch train_sweep_slurm.sh` runs the four β values
    one at a time (a Slurm array with `%1`), as `VAE_EXPERIMENT=atlas_sweep`. Then the final run is
    `VAE_EXPERIMENT=atlas_final VAE_BETA=<β> sbatch --export=ALL train_slurm.sh`.
  - **Sweep:** β ∈ {0.01, 0.05, 0.1, 0.2}, about 16k steps each (32,768 samples × 32 epochs,
    about 3 h each, about 12 h in total on MPS with the exact loss). Choose the largest β whose
    synthetic validation ES prediction error is within +10% of the best. Score each run by its
    mean val_recon over the last 5 epochs, not its best epoch: in the β=0.01 run val_recon swung
    by about ±10% between epochs (decided 2026-12-04). `uv run scripts/pick_sweep_beta.py`.
  - **Full run:** that β alone for about 33k steps (32,768 samples × 64 epochs, about 6 h on MPS),
    with early stopping.
  - Check the first sweep run's loss curve before relying on these numbers. They come from the old
    runs, which had the σ bug, cyclical β and `scheduler.step(val_loss)`.
  - `chamfer_sample=512` would cut about 22% more (full run about 4.5 h). It stays off unless the
    times above slip.
- [ ] **Fixed:** latent size 32 and the 3-label scheme.

### Review of the first full run (2026-12-07)
Run: `atlas_final`, β = 0.2, eX3 job 1561355, `checkpoints/2026-12-05_040332_atlas_final_b0.2/`.
The findings come from `losses.tsv`, the loss plot and the four sweep runs. No baselines have been
computed yet.

- It stopped at its epoch limit (64), not by early stopping. `best.pt` is epoch 61 (val_recon
  110.49), and train_recon was still falling by about 0.2 per epoch.
- 64 epochs took 1 h 39 min on a V100, cache build included, against about 6 h estimated for MPS.
- The rise in val_recon over epochs 1–10 is the α warm-up adding the dense term. val_recon from
  before α reaches 1 can't be compared with later values.
- KL settles at about 30, and train and validation agree. Validation sits below training because
  it decodes the latent mean, while training samples the latent.
- All four sweep runs end with val_recon between 114 and 115, whatever β is. val_recon sums the
  coarse and dense Chamfer distance (mm²) over 3 substructures. With only 94–147 coarse points per
  substructure, much of it may be a fixed floor that no model can lower.

Open items:
- [ ] **Measure val_recon against baselines first.** Run `sbatch eval_slurm.sh`
  (`scripts/eval_baselines.py`, added 2026-12-07). It scores the final run and the sweep runs, in
  the val_recon metric, against these:
  - the coarse-sampling floor;
  - no motion;
  - mean displacement;
  - the linear ED→ES map.

  It also gives the mean nearest-neighbour distance in mm and how many latent dimensions are
  active. This covers the synthetic half of step 3's baselines.
- [ ] **Re-check the choice of β.** The sweep rule picks the largest β within +10% of the best, and
  with all four β tied it can only return the top of the grid (0.2). Pick β again on a metric
  that responds to it (dense-only Chamfer, or mm distances), or extend the grid to 0.5 and 1.0.
  Check how many latent dimensions are active at each β, because the latent-distance OOD score
  depends on them.
- [ ] **Train longer.** About 128 epochs (about 3.3 h on a V100) fits in the 6 h job limit. Don't
  resume from `best.pt` unless the warm-ups are changed too: `resume_from` loads only the model
  weights, so both warm-ups would run again.
- [x] *Done 2026-12-07:* `losses.tsv` has an `lr` column (the encoder group's LR, last column).
- [x] *Done 2026-12-07:* `TrainConfig.select_window` makes `best.pt` and early stopping compare
  the mean val_recon over the last N monitored epochs; `atlas_final` uses 5. A larger validation set
  wouldn't help much: it already has 3,277 hearts, so the noise comes from the weights moving between
  epochs, not from sampling the validation set.

### 3. Retrain and add baselines (F2, F6, F7, F8): needs D3
- [ ] Retrain the reconstruction model and the latent model on the corrected data.
- [ ] Report Chamfer distance in mm for these baselines, on synthetic data **and** on real healthy
  data:
  - no motion (ES = ED);
  - mean displacement;
  - **linear ED→ES regression**.

  On atlas data, ES is an exact linear function of ED (error ≈ 1e-13 mm). The VAE therefore has to
  show its value on real data.
- [ ] Either serve both OOD channels from one model, or also report the reconstruction model's own
  latent OOD score (F4). Today the two channels compare a β=0.01 model with a β=0.1 model.
- [ ] Drop the claim of "Beetz parity", or qualify it as "same metric, different task and data"
  (F7).

### 4. Set the OOD cut-offs on real healthy data (F2, F3, F4): needs D1
- [ ] Run real healthy subjects through the MVD path (`ood_score.iter_mvd`: biv-me → ICP →
  downsample). Take the p95 cut-offs from them, and report their false-positive rate before scoring
  any patient.
- [ ] Rebuild `--self-test` so it can fail:
  - positive control: real healthy subjects pass;
  - negative control: synthetic hearts with an injected motion abnormality fail;
  - both go through alignment and downsampling, which `iter_selftest` (`ood_score.py:467`) skips
    today.
- [ ] Save the healthy reference to disk for each checkpoint. Today it is rebuilt from 1024 fresh
  samples on every run (`ood_score.py:162-203`).
- [ ] Add an ED self-reconstruction score, to separate "ED didn't encode well" from "motion is
  abnormal".
- [ ] Run a sensitivity analysis with and without rotation alignment. ICP may remove base tilt
  (atlas mode 4).
- [ ] Add tests:
  - ICP recovers a known 20° rotation;
  - `mahalanobis` and `recon_error_one` give the right answers on synthetic arrays;
  - a sample from the reference scores at or below p95.

### 5. Rescore the MVD cohort (F4, F5): needs D2 and D5
- [ ] Read exclusions from a data file with a stated rule. Report results with and without them.
  Make keeping every patient the default.
- [ ] Report heart size (EDV, or EDV normalised to height) as an explicit covariate.
- [ ] Make `--recon-ckpt` and `--latent-ckpt` required, and remove the `T:/` defaults
  (`ood_score.py:65-66`).

### 6. Correlate with clinical data (F10): needs D4; no code exists yet
- [ ] Join scores to the clinical CSV on a normalised patient id. Today ids are raw folder names
  (`mvd_dataset.py:173`).
- [ ] Run the pre-specified primary analysis, and correct the secondary OOD sub-scores for multiple
  comparisons.

---

## Cleanup backlog (blocks nothing; do any time)

- [ ] Write one `load_trained(path, device)` that returns the model in `eval()` mode and needs no
  atlas. It replaces six copies of `load_model` in `scripts/`. Also remove the unused `n_points`
  argument from `PointCloudEncoder`/`PointVAE`.
- [ ] Give the label scheme (4-label vs 3-label) one owner: ids, names, the biv-me mapping and the
  atlas counts. Today they are spread over about 10 files.
- [ ] Make the decoder always return a list of tensors, one per substructure, and delete the
  `as_list` workarounds and the stacked-tensor branch in `PointVAE._rescale`.
- [ ] Add `PointVAE.encode(x)`, which applies normalisation, so latent OOD stops running a full
  decode.
- [ ] Take the atlas path from one setting and fail clearly when the file is missing. Tests and
  scripts currently download 56 MB into whichever folder they run from.
- [ ] Split `scripts/ood_score.py` (564 lines) into the scoring math, plots, CSV output and the
  command line.
- [ ] Delete dead code:
  - `scripts/legacy/` (about 4,250 lines, imported by nothing);
  - `vae_loss` and `substructure_chamfer`;
  - the unused `SigmoidSchedule` and `StepSchedule`;
  - `n_sub_points`;
  - the unused `split_by_substructure` import in `train.py:50`;
  - the EMD loss, or else set `emd_eps≈40`;
  - the unused dependencies `scikit-learn`, `torch-geometric` and `torchvision`.
- [ ] Remove the duplicate `_build_tensor`/`_build_array` in `point_cloud_dataset.py:239-276`.
- [ ] Move the CLI and diagnostic scripts out of `datasets/` into `scripts/`, which also removes
  the `sys.path` hacks.
- [ ] Collapse the five near-copy experiment dicts in `train.py:514-585` into one base dict plus
  overrides.
- [ ] `scripts/plot_synthetic_hearts.py:53-54` plots N(0, 1.3²) hearts, not the training
  distribution. Re-check it after step 1.
- [ ] Fix the stale docs:
  - `CLAUDE.md`: `test.py` doesn't exist; the device default is "cuda", not "mps"; the status of
    steps 2/4/5 is out of date; it says no checkpoints exist, but they do.
  - The `mvd_dataset.py:18-20` docstring says no alignment is needed, but the code aligns.
  - The decoder and VAE docstrings say "4 substructures".
  - `models/README.md` and `datasets/README.md`.
  - The `models/__init__.py` docstring.
  - The DCD docstring says α=1000; the code uses 0.10.

---

## What the reviews could not verify

- Any trained-model number. No checkpoints, logs or OOD outputs were in the tree; they are on `T:/`.
- Which ukb-atlas version the HPC training runs used, and so whether F1 inflated the spread
  (1.3.1) or collapsed it.
- Whether biv-me `EPICARDIAL` includes the RV free-wall epicardium, which the atlas removed.
- Fit to the clinical hypothesis: Monopoli FIMH 2025 and the project brief were not available.
- The research-integrity skill's second, adversarial reading was not done.
