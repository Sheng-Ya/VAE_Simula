# Biventricular Shape and Motion Modelling with a Point-Cloud VAE

SUBTITLE: Project analysis and handover note — UK Biobank normals versus the Oslo MAD/MVP cohort

META: Project | SSCP 2026, "Analyzing motion signatures in valvular heart disease using biventricular shape modelling"
META: Prepared by | [author name]
META: Date | September 2026
META: Supervisors | Giulia Monopoli, Molly Maleckar, Nickolas Forsch (supporting: Andrew McCulloch, Joakim Sundnes) — Simula Research Laboratory / ProCardio Centre, Oslo University Hospital
META: Code | github.com/Sheng-Ya/VAE_Simula (fork of ComputationalPhysiology/ukb-shape-vae)
META: Purpose | Replaces the written report. Records every experiment, the reasoning and literature behind each decision, the files involved, and all results including those not presented.

TITLEPAGE

TOC

## 1. Purpose, audience and how to read this document

This document is a technical handover. No written report was produced for the project, so this note serves in its place: it records what was done, in what order, why each decision was taken, which files implement it, and what every experiment produced — including the negative results and the analyses that were never presented in the group meetings.

It is written for two readers. The first is a supervisor who saw the presentation and wants the numbers, the caveats, and a map of the repository. The second is a new student or postdoc who inherits the project, has never seen the code, and needs to understand not just what the scripts do but why the model is configured the way it is. For that second reader, the theory sections (Section 3) explain each concept at the point where a decision depended on it: what a variational autoencoder is before the architecture is described, what the KL term does before the choice of its weight is justified, and what Chamfer distance is before the loss experiments are recounted.

The repository itself has been shared, and `scripts/` holds 40 files — 26 live tools plus 14 superseded ones folded into `scripts/legacy/` during handover cleanup. **Section 10 is the guide to it**: what came from upstream and what this project added (10.2), the six files to read first (10.3), which scripts are current and which are superseded (10.7 to 10.10), and a traceability table giving the script and command behind every figure and number in this document (10.11). A reader who wants the code rather than the reasoning can go there directly.

The narrative is deliberately chronological in Section 6, because the configuration of the final model is only intelligible as the end point of a sequence of diagnoses. Several apparently arbitrary settings — a density temperature of 0.004, per-substructure point budgets of 94, 113 and 147, two models differing only in one hyper-parameter — are the direct residue of specific failures, and each is traced to the observation that forced it.

Three conventions are used throughout. **Coverage** is the root-mean-square distance from each ground-truth point to its nearest predicted point, in millimetres; it measures whether the prediction reaches the whole true surface. **Precision** is the reverse direction, from each predicted point to its nearest ground-truth point; it measures whether predicted points lie on the true surface rather than spraying off it. **Spread** is the ratio of the predicted mean radius to the ground-truth mean radius for a substructure, expressed as a percentage; it detects systematic inflation or deflation that the two distance metrics can partially mask.

> Status in one paragraph. The healthy normative model is trained, validated and at parity with the published reference method. The disease cohort is ingested, aligned and scored. Reconstruction-error out-of-distribution detection flags every patient in the working cohort; latent-space detection flags none. The clinical correlation (brief Task 6) and a real-healthy control for domain shift were not completed, and are the two things a successor should do first.

## 2. Background

### 2.1 The clinical problem

Mitral annular disjunction (MAD) and mitral valve prolapse (MVP) are increasingly recognised as a cause of ventricular arrhythmia in patients who have no other apparent structural heart disease. The mechanistic hypothesis is that abnormal traction on the mitral annulus and the adjacent basal myocardium produces localised mechanical stress, regional remodelling and, eventually, an arrhythmogenic substrate. Because the annulus and the basal wall move most during systole, the abnormality is expected to be visible in how the ventricle contracts, not only in how it looks at rest.

The supervisors' own work established the shape half of that hypothesis. Monopoli et al. (FIMH 2025) built left-ventricular point clouds from short-axis CMR in 97 MAD patients from the Oslo ProCardio cohort, 75% of whom also had MVP, and applied principal component analysis to the end-systolic (ES) shapes. Of 66 patients without arrhythmia and 31 with documented arrhythmia, mode M3 — skewing and tilt with basal curling, accounting for 16% of shape variance — was significantly associated with arrhythmia (p = 0.04), and M2 with non-sustained ventricular tachycardia (p = 0.01). End systole was analysed because MAD and MVP are clinically assessed at ES.

A student project supervised by the same group (Adde, Schuijt, Vucevic and Ziegenbein) extended that analysis from static ES shape to end-diastolic geometry and to systolic motion, defined as the ES-minus-ED displacement, in 91 MVP/MAD patients. End-diastolic modes M1 (size) and M2 (sphericity), and motion modes M3 (circumferential contraction) and M6 (regional wall displacement), were associated with arrhythmia, with sex stratification adding further associations. That project is the direct predecessor of this one, and it is the reason this project exists: it established that motion carries signal, using a linear method.

### 2.2 Why a variational autoencoder rather than PCA

The project brief replaces PCA with a non-linear model, and the reasoning was recorded in the first project meeting. PCA is the standard statistical shape modelling tool in cardiac analysis because its modes are interpretable and its computation is trivial, but it has four properties that limit it here. It captures only linear relationships; it does not necessarily preserve local structure in the transformed space; it is sensitive to outliers and missing values; and, critically for clinical data, it requires high-quality mesh representations with vertex connectivity shared across the entire dataset, which is difficult and time-consuming to obtain from clinical images.

A point-cloud variational autoencoder relaxes the correspondence requirement — a point cloud has no connectivity to preserve — and its encoder and decoder are non-linear, so it can represent shape variation that no linear basis captures with a comparable number of modes. The second meeting fixed the framing that the rest of the project followed: train on healthy end-diastole to end-systole "wall motion", apply the trained model to mitral valve disease, and look at **reconstruction error first** and the latent space second, on the reasoning that where a healthy model fails on a diseased heart is itself the diagnostic signal.

That ordering turned out to be the most important methodological decision in the project, and Section 7 shows why: the reconstruction channel carries essentially all of the disease signal, and the latent channel carries almost none.

### 2.3 The normative-model framing

The model is a normative benchmark, not a classifier. It is trained only on healthy anatomy, so it learns the healthy mapping from an ED shape to the ES shape that a healthy heart of that geometry would adopt. Presented with a diseased heart, it predicts the ES that heart *should* have reached, and the discrepancy against the ES it actually reached is the out-of-distribution (OOD) signal. This framing has a specific consequence for model tuning that is easy to get wrong: reconstruction quality must be good enough that the healthy residual does not swamp the disease signal, but a model powerful enough to reconstruct *diseased* motion accurately would destroy the very gap being measured. Section 6.14 returns to this when judging the latent-dimension sweep.

One departure from the reference architecture follows from the same framing. Beetz et al. (2025) feed ED and ES concatenated and reconstruct both, so their reconstruction error measures static shape fidelity. Here the model takes **ED only as input and predicts ES**, so its error measures abnormal *motion*. This is a deliberate change and the reason the project can claim to study motion signatures at all.

### 2.4 The six tasks of the brief, and their status

TABLE:
| # | Task | Status | Where |
| 1 | Generate synthetic healthy BiV point clouds (ED-GT, ES-GT) from the UKBB atlas | Complete | `datasets/point_cloud_dataset.py` |
| 2 | Derive MVD point clouds (ED-GT-MVD, ES-GT-MVD) from Oslo CMR via biv-me | Complete (meshes supplied pre-fitted) | `datasets/mvd_dataset.py`, `datasets/align.py` |
| 3 | Train the healthy point-cloud VAE, ED input, ES prediction | Complete, two production models | `train.py`, `models/` |
| 4 | Apply the healthy model to MVD: ED-GT-MVD to ES-SYN-MVD | Complete | `scripts/ood_score.py` |
| 5 | Quantify OOD by latent deviation and by reconstruction error | Complete | `scripts/ood_score.py` |
| 6 | Relate the OOD metrics to clinical MAD/MVP characteristics | **Not done** — clinical CSV never linked | — |

Two items outside the numbered tasks also remain open: a real-healthy control to separate disease from the synthetic-versus-real domain shift (Section 8.2), and the correspondence-based loss identified as the largest remaining accuracy lever (Section 6.11).

## 3. Theory: the concepts each decision depended on

This section explains the machinery. A reader who already knows variational autoencoders and point-cloud losses can skip to Section 4.

### 3.1 Autoencoders and the variational extension

An autoencoder is a pair of networks. The encoder compresses an input into a low-dimensional vector, the latent code; the decoder expands that code back into the input space. Training minimises the discrepancy between the input and its reconstruction, so the latent code is forced to retain whatever is needed to rebuild the shape. With 5,660 three-dimensional points compressed to 32 numbers, the model must discover the small number of degrees of freedom along which hearts actually differ.

A plain autoencoder has no constraint on the geometry of its latent space. Codes can be scattered arbitrarily, with holes between them, so a point sampled between two training hearts need not decode to anything anatomically plausible, and distances in the latent space carry no calibrated meaning. A variational autoencoder (Kingma and Welling, 2014) fixes this by making the encoder output a *distribution* rather than a point: for each input it produces a mean vector and a variance vector, defining a Gaussian, and the decoder is trained on samples drawn from that Gaussian. A second loss term pulls every one of those per-input Gaussians toward a common prior, the standard normal N(0, I). The result is a latent space that is populated and continuous, which is what makes latent-space distance a usable anomaly score and latent traversal a usable visualisation.

Sampling is not differentiable, so training uses the reparameterisation trick: instead of sampling z directly from N(mu, sigma squared), the network computes z = mu + sigma * epsilon with epsilon drawn from N(0, I). The randomness is moved into an input that carries no gradient, and the gradient flows through mu and sigma as ordinary tensors. In this repository this is `PointVAE.reparameterize`, and at evaluation time `model.eval()` makes it return mu deterministically — which is why every analysis script in `scripts/` calls `eval()` before encoding, and why the OOD scores are reproducible.

### 3.2 The loss: reconstruction plus KL divergence

The VAE objective is the evidence lower bound, which in practice is implemented as two terms:

```
L_total  =  L_reconstruction  +  beta * L_KL
```

The first term is the geometric error between the predicted ES cloud and the true ES cloud (Section 3.5). The second is the Kullback-Leibler divergence from each input's posterior Gaussian to the N(0, I) prior. KL divergence measures how far one probability distribution is from another, in nats; for two Gaussians it has a closed form, implemented in `models/loss.py` as `kl_divergence`. It is zero only when the posterior is exactly the prior.

The intuition that survived the whole project is a luggage analogy. The latent code is a suitcase, the KL term is the baggage fee, and beta is the fee rate. A high total KL means the model is packing a great deal of input-specific information into the latent code. A KL near zero means the suitcase is empty: the encoder outputs the prior regardless of the input, the decoder ignores the latent, and the model has suffered *posterior collapse*. Both extremes are failure modes, and the KL value logged each epoch in `losses.tsv` is the fastest diagnostic of which regime a run is in.

FIG: checkpoints/latent_activity/vae_recon_error_intuition.png | What the reconstruction term measures: the geometric distance between a shape and its decoded reconstruction, under nearest-neighbour (Chamfer) matching, for a good and a poor reconstruction. Schematic, generated by `scripts/plot_vae_loss_intuition.py`.

FIG: checkpoints/latent_activity/vae_latent_beta_intuition.png | What the beta-weighted KL term does. As beta grows, the KL term pulls the latent codes toward the prior N(0, I): the latent goes from scattered off-prior islands with gaps between them to a smooth blob that fills the prior. Schematic, generated by `scripts/plot_vae_loss_intuition.py`.

### 3.3 What beta is, and why it needed care here

Beta is the scalar weight on the KL term, introduced as a tunable quantity by Higgins et al. (2017) in the beta-VAE. At beta = 1 the objective is the standard ELBO. Raising beta buys a more prior-like, more disentangled latent space at the cost of reconstruction accuracy; lowering it buys accuracy at the cost of latent structure, and in the limit beta = 0 the model is an ordinary autoencoder. Beetz et al. (2025), the architecture this repository follows, used beta = 0.2.

Beta cannot be chosen from the literature alone, because its correct magnitude depends on the *units of the reconstruction term*. Here the reconstruction loss is a Chamfer distance on coordinates in millimetres, so it is measured in squared millimetres and takes values in the tens at convergence, while the KL is measured in nats and takes values near 150. A textbook beta of 1 would therefore make the KL term comparable to or larger than the reconstruction term, and a beta small enough to preserve accuracy makes the KL term almost inert. The practical rule used in this project is to pick the ballpark by the ratio: beta* is approximately R/K, where R is the reconstruction value and K the KL value read from `losses.tsv`, which gives the point at which the two terms are comparable. With K around 150 and R in the range 30 to 50, beta* is approximately 0.2 — confirming that Beetz's value is of the right order for this loss scale, that beta = 1 would be too high, and that beta = 10 would collapse the latent.

This is the reasoning behind the single most visible configuration choice in the project: **two production models were trained, identical except for beta**. One at beta = 0.01 serves the reconstruction channel, where the objective is the lowest possible healthy error floor. One at beta = 0.1 serves the latent channel, where the objective is a regularised, prior-matched latent in which distances mean something. Section 6.12 gives the measured KL values, 151 and 87 respectively, and Section 6.13 shows that the latent does not collapse at either.

A related result saved a planned experiment. The latent OOD score is a Mahalanobis distance, which is invariant to affine transformation of the space it is computed in. Beta's dominant effect on the latent is exactly such a rescaling, so **raising beta cannot push diseased hearts further from healthy ones in Mahalanobis terms** — the scaling cancels. Beta changes calibration, which dimensions are active, and the non-linear geometry, but it cannot manufacture separation. A beta sweep was therefore downgraded to low value, and the informative sweep was over latent dimensionality instead (Section 6.14).

### 3.4 KL annealing, and why the cyclical form is used

If the KL term is applied at full strength from the first step, the model can satisfy it trivially — by emptying the suitcase — before the decoder has learned to use the latent code at all. That is posterior collapse, and it is the standard failure mode of VAE training. KL annealing prevents it by ramping beta from zero to its target during training, so that the model first learns to reconstruct and only then pays for the information it is using.

The simplest form is a single monotonic ramp, which has a known weakness: once the ramp completes, the model has one opportunity to settle, and if it has already drifted toward an uninformative latent there is no mechanism to recover. Fu et al. (2019) proposed **cyclical annealing**, in which beta repeatedly ramps from zero to its maximum and then resets, producing a sawtooth. Each reset temporarily removes the pressure on the latent, allowing it to re-fill with information, and each subsequent ramp re-imposes the structure. In this repository that is `CyclicalSchedule` in `models/schedules.py`, driven by epoch with `cycle_steps = 25`: beta ramps over roughly 12 epochs, holds for roughly 13, resets, and repeats for about 12 cycles across a 300-epoch run.

Two consequences matter for anyone reading the code or the checkpoints. First, every value of beta quoted in this document and in the configuration files is **beta_max**, the peak of the sawtooth, not a constant. Second, `best.pt` is selected as the minimum of `val_loss = val_recon + beta * val_kl`, and during a ramp phase beta is smaller, so the weighted KL contribution is smaller and the total is artificially lower. Checkpoint selection is therefore biased toward ramp-phase epochs. The beta = 0.1 model's `best.pt` at epoch 232 sits mid-ramp at an effective beta of 0.05. This is immaterial here because the run had converged — epoch 232 at beta 0.05 has KL 87.67, epoch 250 at beta 0.10 has KL 87.28, and the reconstruction is identical — but it would matter for an unconverged run, where a hold-phase epoch (249 or 269) should be taken instead.

A separate schedule should not be confused with this one. Alpha is a one-time linear ramp (`LinearSchedule`, `alpha_warmup = 20`) on the weight of the *dense* reconstruction term relative to the coarse term. It rises once and stays at 1. An earlier version of the alpha schedule caused a checkpoint-selection bug described in Section 6.2.

FIG: checkpoints/beta_kl_schedule.png | The cyclical KL schedule in the two production runs. The sawtooth is beta over epochs, overlaid with the logged validation KL; the marker shows the phase at which `best.pt` was selected. The beta = 0.1 model's best checkpoint sits mid-ramp at an effective beta of 0.05 — immaterial at convergence, but a trap in an unconverged run. Generated by `scripts/plot_beta_kl_schedule.py`.

### 3.5 Measuring the distance between two point clouds

A point cloud has no vertex ordering, so reconstruction error cannot be a simple per-point difference unless the two clouds are in correspondence. Four losses were implemented and tried; all live in `models/loss.py`.

**Chamfer distance** matches every point to its nearest neighbour in the other cloud and averages the squared distances, symmetrically in both directions. It is cheap, robust, and has no scale parameter. Its known weakness, documented since Fan et al. (2017) and Achlioptas et al. (2018), is that it is mean-seeking: because it rewards being near *some* true point rather than covering the true distribution, it tolerates predictions that collapse toward the interior of a shape, and it is blind to point density, so predicted points may clump.

**Density-aware Chamfer distance** (DCD, Wu et al. 2021) multiplies each matched pair by a term of the form 1 - (1/n) * exp(-a * d^2), which both discounts points that are matched many times — penalising clumping — and bounds the per-pair contribution. The bounding is the problem: the temperature `a` must be matched to the coordinate scale. This was the single most consequential mis-configuration in the project and is documented in Section 6.2.

**Earth mover's distance** (EMD) solves an optimal-transport problem, producing a near-bijective matching that forces the prediction to cover the true distribution rather than concentrating on its dense parts. Achlioptas et al. (2018) showed it is the more faithful metric for generative point-cloud models. It is implemented here as an entropy-regularised Sinkhorn solver. It requires the two clouds to have comparable point counts, and Section 6.6 shows what happens when they do not.

**Density-weighted Chamfer distance** was written for this project: each ground-truth point's coverage error is weighted by the inverse of the local ground-truth point density, so thin and sparsely sampled structures contribute proportionally more gradient. It was written to target a specific measured failure (Section 6.5) and is the "right" version of what DCD's mapping-frequency term only half-achieves.

The cross-paper observation that frames all of this is in Section 6.11: the two comparable papers whose data *has* point correspondence both train with a plain per-point mean-squared error and never use Chamfer at all. Chamfer is the no-correspondence toolset, adopted here by inheritance from Beetz et al. (2025), whose raw-MRI clouds genuinely lack correspondence. This project's data has correspondence, which makes the entire Chamfer family a second-best choice — a finding that arrived too late in the project to act on.

### 3.6 The architecture

The model in `models/vae.py` mirrors the multi-class point VAE of Beetz et al. (2025).

The **encoder** (`models/encoder.py`) is PointNet-style. Each point is processed independently by shared 1-D convolutions — from the 4 input channels (x, y, z and the substructure label) to 256, with a residual projection, then to 1024 — followed by a global max-pool across points, which produces a single fixed-length vector regardless of how many points were supplied. Two linear heads map that vector to the latent mean and log-variance. Permutation invariance and count flexibility are both properties of the max-pool, and the second one matters practically: the disease meshes have different point counts from the atlas, and the encoder accepts them natively.

The **decoder** (`models/decoder.py`) is a two-stage FoldingNet-style design (Yang et al., 2018). An MLP maps the latent code to a coarse set of m patch centres per substructure; the folding stage then attaches a 4x4 grid to each centre and deforms it into a local surface patch, so the dense output has m * 16 points per substructure. The advantage is that the decoder emits a smooth, locally continuous surface rather than a cloud of independent points. The disadvantage — a 2-D grid folded into 3-D struggles with thin tubes, high curvature and branching topology — is a documented limitation of the folding family (Yang et al., 2018; Groueix et al., 2018) and reappears in Section 6.5 as the residual error on the right-ventricular outflow tract.

Two modifications were made to the decoder during the project and are described where they arose: per-substructure point budgets (Section 6.8) and input coordinate normalisation (Section 6.8).

## 4. Data

### 4.1 The healthy training data is synthetic, and that is deliberate

Training uses the UK Biobank biventricular atlas of Mauger et al. (2019): 4,329 CMR studies, fitted by diffeomorphic registration to a shared subdivision-surface template at ED and ES, with a 630-subject no-risk reference subgroup. The atlas is distributed as principal component modes at cardiacatlas.org and is stored here as `data/UKBRVLV.h5` (56 MB), consumed through the `ukb-atlas` package.

`datasets/point_cloud_dataset.py` does not read stored subjects. It samples a PCA score vector, drawing each mode independently from N(0, sigma_i^2) with sigma_i the square root of that mode's explained variance, and back-projects it through `ukb.atlas.generate_points` to obtain a matched ED and ES pair. Because both phases are generated from the *same* score vector, the pair is coupled: the ED shape and the ES shape belong to the same virtual subject. The dataset therefore supplies an effectively unlimited number of anatomically plausible healthy hearts, and `dataset_length` controls how many are drawn per epoch.

> This has a consequence that must be stated whenever the model's non-linearity is discussed. The atlas ED-to-ES map is **linear**: both phases come from the same PCA scores, so a linear model reconstructs healthy motion essentially perfectly, and the VAE's non-linear capacity is unexercised on the synthetic training data. The VAE is justified by its behaviour on real data and by being the reference method for this class of problem, not by any advantage demonstrable on the training distribution. A supervisor asked about this; it is a genuine limitation and is repeated in Section 12.

Each sample is a (4, N) tensor: three coordinate channels in millimetres plus a substructure label channel. Valve labels 5 to 8 are dropped, leaving roughly 5,660 structural points per heart.

FIG: checkpoints/latent_activity/synthetic_hearts_mesh_gallery.png | A gallery of synthetic healthy hearts drawn from the atlas, rendered as surfaces. Each is a fresh PCA score vector back-projected through `ukb.atlas.generate_points`; this is the training distribution the normative model sees. Generated by `scripts/plot_synthetic_hearts_mesh.py`.

FIG: checkpoints/latent_activity/pca_traversal_atlas.png | The linear shape space underlying the training data: traversal of the top three atlas PCA modes at -3, 0 and +3 population standard deviations, with all other modes held at zero. This is the figure to compare against the VAE's learned latent traversal (Figure 30) — the VAE's modes are not required to align with these. Generated by `scripts/plot_pca_traversal_atlas.py`.

### 4.2 Substructure labels and point counts

The atlas provides four labelled structures. Their point counts are unequal by a factor of 30, which becomes important in Section 6.8.

TABLE:
| Label | Structure | Atlas points | After the 3-label merge |
| 1 | LV endocardium | 1500 | 1500 (LV) |
| 2 | RV endocardium | 1724 | 1802 (RV, including free wall) |
| 3 | RV free wall | 78 | merged into label 2 |
| 4 | Epicardium | 2358 | 2358, relabelled 3 |

### 4.3 The disease cohort

The Oslo MVD cohort was supplied by the supervisors as VTK surface meshes through a shared Google Drive, already fitted with biv-me; biv-me was not run as part of this project. Inspection established the following, and all of it is encoded in `datasets/mvd_dataset.py`.

Each patient directory holds three structures, each as a full cardiac-cycle time series of 25 to 39 frames: `LV_ENDOCARDIAL` (1,572 points), `RV_ENDOCARDIAL` (1,956 points, with the free wall already embedded) and `EPICARDIAL` (2,502 points). The files are ASCII PolyData triangle meshes in millimetres. There is no label array inside the files — the structure is identified by the filename. Point counts are identical across every frame and every patient, which confirms a fixed biv-me template and therefore both within-patient and cross-patient correspondence.

**End diastole is frame 0**, the acquisition convention, verified by checking that every patient's LV volume curve is diastolic at frame 0. **End systole is the frame of minimum LV cavity volume**, computed with pyvista. The endocardial surfaces are open at the valve plane (approximately 72 boundary edges), so the volume is not watertight, but it tracks the cardiac cycle well enough to locate the minimum, and a convex-hull calculation was used as a cross-check. `datasets/view_patient_frames.py` was written to verify this per patient: it plots the per-frame LV volume curve, renders a montage of frames, and offers an interactive slider.

### 4.4 Decision: merge the RV free wall rather than drop it

The disease meshes embed the RV free wall inside the RV label, so the cohort has three labels where the atlas has four. The supervisors left the harmonisation to us. Two options existed: drop the free wall from the healthy data, which is what Beetz et al. (2025) do — they model only LV endocardium, RV endocardium and LV epicardium — or merge it into the RV.

**The free wall was merged, not dropped** (`merge_rvfw=True` relabels RVFW 3 to RV 2, and EPI 4 to 3). For a valve disease study the free wall is anatomically relevant tissue and discarding it would remove points from a region where tethering effects could appear. Merging keeps every point and only changes which loss term owns it. The merge had a second, unplanned benefit: the free wall was the model's worst-reconstructed structure, and folding it into the much larger RV lowered the headline error, which is visible in the 4-label to 3-label comparison in Section 6.12.

This decision forced a re-train. A 4-label model cannot be applied to 3-label data, so the two production models are 3-label runs, and the earlier 4-label results in Section 6 are developmental rather than deliverable.

### 4.5 Decision: rigid ICP alignment of the disease meshes into the atlas frame

This was the subtlest data issue in the project and the one most likely to be missed by a successor.

The atlas is **canonical**: every synthetic heart is generated in the same reference frame, and the sample-to-sample rotation spread is about 0.5 degrees. A model trained on it therefore has essentially zero rotation tolerance. The encoder is not rotation-equivariant: presented with a rotated heart R·x it returns f(R·x), which is not R·f(x), so the predicted ES drifts away from the equally rotated true ES and the reconstruction error grows with the pose offset. The biv-me meshes sit in patient and scanner coordinates and are rotated by 3 to 20 degrees relative to the atlas. Feeding them unaligned would flag tilted but otherwise healthy hearts as out of distribution.

The fix is a label-aware rigid ICP of each patient onto the cached atlas mean shape (`datasets/align.py`). The reference is the atlas mean, never another patient: every patient is tilted to some degree, so only the canonical frame the model was trained in is a valid target. The rotation is estimated from the ED frame and applied to both ED and ES about a shared centroid, which preserves the ED-to-ES motion that the model is supposed to measure. Validation: a synthetic 25-degree rotation was recovered as 24.99 degrees with the residual falling from 0.24 to 0.017; the patient-187 overlay snaps onto the atlas; and post-alignment nearest-neighbour distance to the atlas is 0.037 to 0.070, against a healthy baseline of about 0.083 for an atlas sample against the atlas mean — so the remaining discrepancy is genuine shape, not misalignment.

Alignment is **unconditional**: `align=True` is the default in `load_patient`, so every case is rotated into the atlas frame before it is scored. There is no per-case decision about whether rotation is needed. Position and scale need no handling, because `PointVAE(normalize=True)` centres and unit-scales each input internally; only rotation must be corrected externally.

The alignment is verified with `datasets/check_alignment.py`, which reports each patient's rotation angle against the atlas together with the nearest-neighbour residual before and after alignment, and flags any case whose residual fails to improve. That report is also the guard against a future export arriving in a different coordinate convention: the ICP is a local method, so a grossly misoriented case would converge wrongly, and it would show up there as a large angle with no improvement in residual. `datasets/orient_check_patient.py` renders the same check visually for one patient, before and after.

FIG: checkpoints/ood_results/rotation_sensitivity.png | Why alignment is mandatory. Reconstruction error grows with the pose offset between the input heart and the canonical atlas frame, because the PointNet encoder is not rotation-equivariant. This figure was produced in response to a supervisor question and was not presented. Generated by `scripts/rotation_sensitivity.py`.

## 5. The model and the training infrastructure

### 5.1 Configuration

Every hyper-parameter lives in the `TrainConfig` dataclass in `configs/train_config.py`, which is the single place to look when reading a checkpoint's saved configuration. Section 10.4 lists the model and training modules file by file, and Section 10.3 gives the order in which to read them. The fields that carry project-specific meaning are:

TABLE:
| Field | Meaning | Production value |
| `recon_loss` | Which geometric loss (Section 3.5) | `"chamfer"` |
| `beta_max` | Peak of the cyclical KL weight (Section 3.4) | 0.01 (recon model) / 0.1 (latent model) |
| `cycle_steps` | Epochs per beta sawtooth cycle | 25 |
| `alpha_warmup` | Epochs over which the dense-recon weight ramps | 20 |
| `latent_dim` | Latent dimensionality | 32 |
| `m` / `m_per_sub` | Coarse patches per substructure; dense output is 16x this | `(94, 113, 147)` |
| `merge_rvfw` | Fold the RV free wall into RV for 3-label compatibility | `True` |
| `substructure_labels` | Labels the loss iterates over | `(1.0, 2.0, 3.0)` |
| `normalize_coords` | Unit-scale the input, rescale the output to mm | `True` |
| `dataset_length` | Synthetic samples drawn per epoch | 16384 |
| `cache` / `cache_workers` | Precompute the epoch's data once, in parallel | `True` / 32 |
| `dcd_alpha` | DCD temperature — only used by the DCD loss | 0.004 |

### 5.2 The experiment registry

`train.py`'s `main()` is a registry of named experiments, each a dictionary merged over a shared `base`. The active experiment is selected by the `VAE_EXPERIMENT` environment variable, defaulting to `chamfer_crisp`. This exists because every configuration in Section 6 needed to be reproducible months later and runnable in parallel on separate GPUs without editing source between launches.

```
VAE_EXPERIMENT=chamfer_crisp_3label CUDA_VISIBLE_DEVICES=0 uv run python -u train.py
```

> The default is `chamfer_crisp`, not the production 3-label model. Forgetting to set `VAE_EXPERIMENT` launches the wrong run; this happened once during the project and cost a GPU-day. Check the `Experiment:` line that `train.py` prints at start-up, and the `run_tag` in the checkpoint folder name.

Registered experiments, in the order they were created: `dcd`, `chamfer`, `emd_finetune`, `dwc_finetune`, `chamfer_crisp`, `chamfer_crisp_rvfw5`, `dwc_crisp`, `chamfer_crisp_3label`, `chamfer_crisp_3label_b1`, `chamfer_crisp_3label_b1_z48`, `chamfer_crisp_3label_b1_z64`.

### 5.3 Training loop and outputs

`Trainer` in `train.py` uses AdamW with separate encoder and decoder learning rates, `ReduceLROnPlateau`, gradient clipping, and early stopping on validation reconstruction once alpha has plateaued. Each run writes to `checkpoints/<timestamp>_<run_tag>/` and produces `losses.tsv` (per-epoch train and validation reconstruction, KL, alpha and beta), `best.pt`, and periodic `checkpoint_epoch_*.pt`. The saved checkpoint carries its own configuration, which every analysis script reads in order to rebuild the model with the right latent dimension, point budgets and label scheme.

### 5.4 Dataset caching

The atlas back-projection is CPU-bound and was the training bottleneck: roughly 70 seconds per epoch with the GPU near idle. Setting `cache=True` precomputes the whole epoch's dataset once and holds it in memory, after which epochs are GPU-bound; 100 epochs fell from about 1 hour 43 minutes to about 16 minutes. The cache build itself is parallelised across cores via `cache_workers` using a process pool, with BLAS threads capped at one per worker, and was verified bit-identical to the serial build (`scripts/smoke_cache.py`). On a many-core machine the cores accelerate only the cache build, not cached training; `num_workers` is set to 0 automatically when the cache is active, because a DataLoader worker pool would only copy already-resident tensors.
PAGEBREAK

## 6. The experiment chronology: what was changed, why, and what happened

This is the core of the handover. Each subsection states the observation that prompted a change, the change itself, the theory or paper that justified it, the measured outcome, and the decision taken. Runs marked *not adopted* are recorded deliberately: several are informative negative results, and a successor who does not know they were tried will try them again.

All millimetre metrics come from `scripts/analyze_run.py` or, for models with per-substructure point budgets, `scripts/analyze_crisp_run.py`. They are computed on held-out synthetic hearts, and they are comparable across runs. The reconstruction number printed by `test.py` is **not** comparable across runs and should be ignored — it is the raw value of whichever loss was configured, and both the DCD saturation and the point-budget changes alter its scale.

TABLE:
| # | Run / experiment | Key change | Coverage | Precision | Verdict |
| 0 | `2026-07-16_2028` | First full training run, DCD, latent 16 | 7.17 | 5.54 | Baseline; beat both sanity baselines but diffuse |
| 1 | `2026-07-20_1509` | latent 16 to 32 | 8.80 | 5.91 | **Not adopted** — capacity was not the constraint |
| 2 | `2026-07-20_2059` | `dcd_alpha` 0.10 to 0.004, m 256 to 128, encoder LR | 6.84 | 5.20 | Adopted; unstuck the RV but revealed deflation |
| 3 | `2026-07-21_1035` / `_1219_cached` | DCD to plain Chamfer | 2.62 | 3.40 | Adopted — the single largest improvement |
| 4 | `2026-07-21_1359_emd_finetune` | EMD fine-tune | 3.85 | — | **Reverted** — regressed |
| 5 | `2026-07-21_1720_dwc_finetune` | Density-weighted Chamfer fine-tune | 2.59 | 3.32 | Marginal Pareto gain; superseded |
| 6 | `2026-07-21_1956_chamfer_crisp` | Long training + point budgets + normalisation | 2.12 | 2.23 | Adopted — best 4-label model |
| 7 | `2026-07-22_0119_dwc_crisp` | DWC on the crisp configuration | 2.23 | 2.26 | **Not adopted** — regressed |
| 8 | `2026-07-22_1147_chamfer_crisp_3label` | 3-label merge, beta 0.01 | **1.94** | **1.99** | **Production — reconstruction OOD channel** |
| 9 | `2026-07-22_1149_..._3label_b1` | 3-label merge, beta 0.1 | 2.05 | 2.13 | **Production — latent OOD channel** |
| 10 | `2026-08-07_1849_..._b1_z48` | latent 32 to 48 | — | — | Sweep; see Section 6.14 |
| 11 | `2026-08-07_1850_..._b1_z64` | latent 32 to 64 | — | — | Sweep; see Section 6.14 |

### 6.1 The first trained model

The first full run (`checkpoints/2026-07-16_2028`, latent 16, DCD loss, 100 epochs) established that the pipeline worked end to end. It was evaluated against two sanity baselines that a motion-prediction model must beat: the **no-motion baseline**, which predicts ES = ED and therefore scores whatever the true ED-to-ES displacement costs, and the **static-template baseline**, which always predicts the population mean ES regardless of input. The model scored 11.23 against 13.77 for no-motion and 14.12 for the static template, so it had learned something about motion rather than memorising an average heart.

It was nonetheless clearly under-fitted. The reconstruction captured gross shape but not surface detail, with coverage 7.17 mm and precision 5.54 mm on a heart spanning roughly 100 mm per axis.

FIG: checkpoints/2026-07-16_2028/full_reconstruction.png | The first trained model. The prediction recovers the gross biventricular form but is visibly diffuse — a cloud in the region of the surface rather than a surface. Everything in Section 6 is a response to this figure.

### 6.2 Experiment 1: widening the latent, a negative result that located two real bugs

The obvious first hypothesis for a diffuse reconstruction is an information bottleneck, so the latent was widened from 16 to 32 dimensions. The encoder learning rate was also raised and early stopping added. The result was **marginally worse**: reconstruction 11.62 against 11.24, coverage 8.80 mm against 7.17 mm, precision 5.91 against 5.54 mm, with the loss plateauing at epoch 21 and never improving over the following 77 epochs.

A plateau reached in a fifth of the training budget and unaffected by doubling the latent size is not a capacity limit. Diagnosis found two distinct causes.

**Cause 1 — the DCD temperature was mis-scaled for millimetre coordinates.** DCD weights each matched pair by a term containing exp(-a·d²). With coordinates in millimetres and `dcd_alpha = 0.10`, that factor is already effectively zero beyond about 7 mm, so any point further than 7 mm from its match contributes **no gradient at all**. The RV was the worst substructure at about 15 mm coverage error, which placed it squarely in the dead zone: the optimiser received no signal to fix precisely the region that most needed fixing. This also explains why extra latent capacity could not help — the information was available, the gradient was not. The reference DCD implementation assumes unit-normalised clouds, where the default temperature of around 1000 is appropriate; nothing in the paper warns that the parameter is scale-dependent, and this cost several days.

**Cause 2 — the decoder over-generated points by 5 to 50 times.** The dense head emitted a uniform 4,096 points per substructure against ground-truth counts of 1,500 (LV), 1,724 (RV), 78 (RVFW) and 2,358 (EPI). Surplus points have nowhere to go but off the surface, which guarantees poor precision and is literally what the diffuse appearance is.

A third problem, unrelated to reconstruction, was found in the same session. `Trainer` selected `best.pt` by lowest raw validation loss, but the reconstruction term is `coarse + alpha · dense` with alpha ramping from 0 over the first 40 epochs, so early epochs were graded on an easier scale and always won. **`best.pt` was epoch 1 — an essentially untrained model.** The fix was to select on validation reconstruction and only after alpha has plateaued, plus early stopping on the same signal. Only the pre-fix run `2026-07-16_2028` is affected; for that run, use its last `checkpoint_epoch_*.pt`. A related selection bias under the cyclical beta schedule is described in Section 3.4, and one further instance remains open: `test.py` picks the last checkpoint by string sort, which chooses wrongly once an epoch number reaches three digits.

FIG: checkpoints/2026-07-20_1509/analysis_reconstruction.png | Experiment 1 (latent 32). Widening the bottleneck did not sharpen anything, which is the evidence that ruled out capacity and redirected the investigation to the loss and the decoder.

### 6.3 Experiment 2: rescaling the loss

Three changes were made together: `dcd_alpha` from 0.10 to **0.004**, which keeps the distance term active out to roughly 30 mm; the coarse patch count `m` from 256 to 128, halving the over-generation; and the encoder learning rate from 1e-4 to 1e-3, since it had been ten times below the decoder's and the encoder was under-trained. Retuning the temperature was preferred over normalising coordinates at this stage because it was minimal, preserved millimetre interpretability, and kept DCD's density term and the KL balance untouched.

The prediction held. Mean coverage improved to 6.84 mm and precision to 5.20 mm, and — the decisive number — **RV coverage fell from 15.2 mm to 9.7 mm**, exactly the region that had been gradient-starved. A direction test confirmed the model was predicting motion rather than echoing its input: the prediction was closer to the true ES (6.18) than to the ED input (7.05). Error also became more uniform across substructures, with the worst case falling from 15 mm to 9.7 mm, which matters for OOD thresholding because a single dominant error region would otherwise set the detection floor.

One regression appeared: a uniform `m = 128` under-serves the epicardium (2,358 ground-truth points), whose coverage worsened from 6.8 mm to 8.6 mm. This is the observation that later motivated per-substructure budgets rather than one global count.

### 6.4 Experiment 3: the deflated heart, and the switch to plain Chamfer

Inspection of the Experiment 2 reconstruction showed that although the numbers had improved, the prediction was concentrated near the septum and sparse on the endocardial and epicardial surfaces. Quantifying the predicted mean radius against ground truth per substructure confirmed **systematic radial shrinkage**: RVFW (septal) 97%, but LV 69%, **RV 60%** and EPI 83%. The model was producing a deflated heart, worst in the RV cavity. This was verified not to be a rendering artefact — an independent `torch.cdist` calculation reproduced the analysis metric exactly, centroids were within about 4 mm, and the coverage median was 1.8 mm against a mean of 6.84 mm, the signature of a long tail at an under-reached periphery.

The cause is the mean-seeking bias of Chamfer-family losses (Fan et al., 2017; Achlioptas et al., 2018), amplified by the new temperature. At `dcd_alpha = 0.004`, exp(-0.004·d²) is close to 1 over the whole relevant range, so the loss had become nearly *distance-insensitive* and no longer penalised sitting inside the true surface. The fix was to stop trying to tune a bounded loss and switch to **plain symmetric Chamfer** (`recon_loss = "chamfer"`), a one-line configuration change.

The theoretical argument for why this cannot be fixed by any choice of temperature is worth recording, because it closes off a whole family of retuning attempts. DCD's per-pair contribution is bounded, so its gradient with respect to distance, proportional to (a/n)·exp(-a·d²), always *decays* as distance grows. There is no value of a that simultaneously pulls in far points and enforces adherence at the surface: small a gives a flat, distance-blind loss, large a gives a dead zone. Plain Chamfer's gradient grows linearly with distance and does both.

The full run confirmed it comprehensively. **Coverage 2.62 mm, precision 3.40 mm, RV coverage 9.7 to 2.66 mm, spread 85 to 94% across all substructures** — deflation resolved, error uniform at 2 to 3 mm, coverage median 1.5 mm and 90th percentile 3.4 mm. This was the largest single improvement in the project, and it came from removing a hyper-parameter rather than tuning one.

> The transferable lesson: a bounded loss hides its own failure. The DCD number was improving while the geometry was deteriorating, because the loss stopped measuring what it was supposed to measure. Whenever a loss has a scale parameter, check the gradient's behaviour across the actual range of the data before trusting the loss value as a progress signal.

FIG: checkpoints/2026-07-21_1035/per_substructure.png | Per-substructure spread ratios after the switch to plain Chamfer. All substructures sit between 85 and 94% of the true mean radius, against 60 to 83% before; the deflated-heart failure is resolved.

FIG: checkpoints/2026-07-21_1035/recon_honest.png | Density-matched overlay, cross-sections and the coverage histogram for the plain-Chamfer model. Median coverage 1.5 mm with a 90th percentile of 3.4 mm; the residual error is now a tail, not a bias.

### 6.5 The residual failure: thin and sparsely sampled regions

With deflation resolved, the remaining visible error concentrated in two places: the **right-ventricular outflow tract** toward the pulmonary valve, and the thin RV free-wall sheet. `scripts/analyze_density_bias.py` quantified the pattern — error scales with local sampling density, with the **sparsest quartile of points at 2.9 mm against 1.6 mm for the densest**, and the RV tube at 3.0 mm against 1.8 mm for the RV bulk.

Three mechanisms contribute, and none of them is specific to VAEs. First, Chamfer is a *mean over points*, so densely sampled regions dominate the gradient and the optimiser spends its point budget where the points are. Second, FoldingNet's 2-D grid cannot fold cleanly into thin tubes, high curvature or branching topology (Yang et al., 2018; Groueix et al., 2018). Third, Chamfer has no correspondence, so nothing prevents predicted points from clustering on the easy, dense part of the surface.

The reframing that made this tractable: these regions **are** in the linear PCA basis — a linear projection reconstructs them exactly — so the failure is not capacity, data or the VAE framework. It is the inductive bias of the loss and the decoder, and therefore epochs, latent dimension and beta cannot fix it. That statement eliminated three plausible-sounding next experiments.

Three fixes were identified and all three were eventually tried: density-weighted Chamfer (Section 6.7), EMD (Section 6.6) and per-substructure decoder budgets (Section 6.8).

### 6.6 EMD: a principled fix that failed for a diagnosable reason

EMD was the theoretically attractive option, because its near-bijective optimal-transport matching forces the prediction to cover the true point distribution rather than concentrating on its dense regions (Achlioptas et al., 2018). Two implementation problems had to be solved first. A naive autograd pass through 100 Sinkhorn iterations exhausts memory, so `emd_loss` was rewritten to solve the transport plan under `no_grad` and then apply it — a memory-safe fixed-plan formulation. And the default entropy regularisation of 0.05 does not converge at millimetre scale: `scripts/check_emd_eps.py` was written to sweep it, and `emd_eps ≈ 40` was required.

The fine-tune (`2026-07-21_1359`, resumed from the Chamfer best) **regressed coverage from 2.62 mm to 3.85 mm and was reverted**. The diagnosis is specific and worth keeping. EMD needs density-matched clouds to form a meaningful near-bijection, and at that point the decoder was emitting a uniform 2,048 points per substructure against ground-truth counts ranging from 78 to 2,358 — a 26-fold over-generation on the free wall. An optimal-transport plan between clouds of grossly mismatched density has no choice but to smear mass, and the entropic blur at eps = 40 compounds it. The failure is not a property of EMD; it is a property of using EMD before fixing point counts. If a successor wants to revisit EMD, it must be run **on top of** the per-substructure budgets of Section 6.8, not instead of them.

FIG: checkpoints/2026-07-21_1359_end_finetune/2026-07-21_1359_emd_finetune_recon_honest.png | The EMD fine-tune, reverted. Optimal transport between clouds whose point counts differ by up to 26 times smears rather than matches; coverage regressed from 2.62 mm to 3.85 mm.

### 6.7 Density-weighted Chamfer, and the check that identified the real constraint

`density_weighted_chamfer_distance` was implemented for this project: each ground-truth point's coverage term is weighted by the inverse of the local ground-truth density within a radius `dwc_radius`, raised to `dwc_power`, so sparse and thin structures contribute proportionally more gradient. A fine-tune from the Chamfer best (`2026-07-21_1720_dwc_finetune`) produced a **mild Pareto improvement with nothing regressing**: the RV tube from 3.02 to 2.84 mm, the sparsest quartile from 2.89 to 2.79 mm, mean coverage from 2.62 to 2.59 mm and precision from 3.40 to 3.32 mm. The free wall remained deflated at 69% spread. It was adopted as a marginal best and then superseded by Section 6.8.

At this point it was unclear whether the residual diffuseness reflected the difficulty of *predicting* ES from ED, or simply the decoder's inability to *represent* a sharp surface. `scripts/es_autoencoder_sanity.py` settles it by training the same architecture as a plain autoencoder — ES in, ES out — so the prediction problem is removed entirely. The result: **ED to ES gives 2.80 mm, ES to ES gives 2.84 mm.** Handing the model the answer does not sharpen it.

That single comparison is the most useful diagnostic in the project. It is consistent with the atlas ED-to-ES map being linear and deterministic, so ED already fully determines ES, and it establishes that **latent dimension, training length, beta and any improvement to the prediction framing are all dead ends for reconstruction fidelity**. The binding constraint is the decoder and the loss. Everything after this point targets those two.

FIG: checkpoints/2026-07-21_1720_dwc_finetune/2026-07-21_1720_dwc_finetune_beetz_style.png | The density-weighted Chamfer fine-tune, rendered in the substructure palette used by Beetz et al. (2025) for comparability. A mild Pareto gain on the sparse regions with nothing regressing, later superseded.

### 6.8 The crisp model: three levers applied at once

Rather than run three more single-variable experiments, all three remaining no-rewrite levers were combined into one configuration, `chamfer_crisp`, trained from scratch. The reasoning was pragmatic — each lever had an independent mechanistic justification and a GPU-day cost, and the target was a usable model rather than an ablation table.

**Lever 1: train roughly an order of magnitude longer.** The Chamfer loss was still descending at epoch 100. Beetz et al. (2025) train for approximately 300,000 gradient steps, about 50 times this project's budget at the time. `dataset_length` was raised to 16,384 and `n_epochs` to 400, giving roughly 92,000 steps. A larger per-epoch sample also guards against overfitting, since every sample is freshly generated.

**Lever 2: per-substructure point budgets.** This is the direct fix for over-generation. The decoder previously emitted a fixed m·16 = 2,048 points per substructure regardless of the ground truth, so the 78-point free wall received 26 times too many points and the surplus sprayed off the thin sheet — the single largest contributor to poor precision. `models/decoder.py` was extended so that `m` may be an integer (uniform, producing stacked tensors, and verified numerically identical to the previous code path: the Chamfer best loaded into the new decoder still scored 2.622 mm) **or** a per-substructure sequence, in which case the decoder returns per-substructure lists. Budgets were set at approximately the ground-truth count divided by 16: `(94, 108, 8, 147)`.

**Lever 3: input coordinate normalisation.** FoldingNet was designed for unit-scale clouds, and its grid initialisation is conditioned accordingly; feeding raw millimetre coordinates is the same class of scale mismatch that saturated DCD. `PointVAE(normalize=True)` centres each input and scales it to unit maximum radius before the encoder, then rescales the decoder output back to millimetres, so the loss remains in mm² and beta and alpha keep their meaning.

The combined run (`2026-07-21_1956_chamfer_crisp`, best at epoch 329) produced **coverage 2.12 mm and precision 2.23 mm**, the best on every axis against Chamfer's 2.62/3.40 and DWC's 2.59/3.32, with spread at 99 to 101% and predicted point counts matching ground truth except on the free wall (128 against 78). **Precision improved most, by roughly 33%**, which attributes the gain primarily to lever 2: removing surplus points removes the off-surface spray that constituted the visible fuzz. Lever 1 hit diminishing returns, with the loss flat by about epoch 220.

> Compatibility note for a successor. Models with per-substructure budgets return *lists*, not stacked tensors. The older analysis scripts (`analyze_run.py`, `plot_per_substructure.py` and `plot_recon_beetz_style.py`, now in `scripts/legacy/`, and `analyze_density_bias.py`) index `dense[:, i]` and will fail on them. Use `analyze_crisp_run.py` and `plot_crisp_run.py`, or apply the shim `if torch.is_tensor(dense): dense = [dense[:, i] for i in range(dense.shape[1])]`.

FIG: checkpoints/2026-07-21_1956_chamfer_crisp_plots/beetz_style.png | The crisp model: long training plus per-substructure point budgets plus coordinate normalisation. Coverage 2.12 mm, precision 2.23 mm, spread 99 to 101%. Compare directly with Figure 7 — this is the same architecture with the loss scale, the point budget and the input scale all corrected.

### 6.9 dwc_crisp: the density weighting does not survive the budget fix

The two best ingredients were then combined: density-weighted Chamfer on the crisp configuration, with the free-wall budget reduced from 8 to 5 so that its dense output (80 points) matched the ground truth (78). The run (`2026-07-22_0119_dwc_crisp`, epoch 280) **regressed to 2.23 mm coverage and 2.26 mm precision** and was not adopted. Density weighting over-expanded the RV to 106% spread and degraded precision from 2.11 to 2.23 mm. The tighter free-wall budget helped that structure's precision (2.71 to 2.62 mm) but hurt its coverage (2.43 to 2.69 mm).

The interpretation is that density weighting and per-substructure budgets are two solutions to the same problem, and stacking them over-corrects. Once the budget matches the ground-truth count, sparse structures are no longer starved of points, and additionally up-weighting their error simply inflates them.

This run closed the no-rewrite regime. Within the Chamfer family and without changing the decoder, the project is at a ceiling of approximately 2.1 mm, and the remaining loss and configuration levers are worth 0.1 to 0.3 mm.

FIG: checkpoints/2026-07-22_0119_dwc_crisp_plots/beetz_style.png | `dwc_crisp`, not adopted. Density weighting on top of per-substructure budgets over-expands the RV to 106% spread; the two mechanisms address the same failure and stacking them over-corrects.

### 6.10 Beetz parity: the apparent gap was a metric mismatch

Throughout the project the working assumption was that this model was well behind the published reference, which reports errors below 1.8 mm against our 2.1 mm. Reading the reference carefully dissolved most of that gap.

Beetz et al. (2025) report a symmetric **mean** Euclidean Chamfer distance over **three smooth substructures** — LV endocardium, RV endocardium and LV epicardium, with no free wall — on an autoencoding task, using real MRI data with approximately 8 mm through-plane voxels, which imposes a noise floor of roughly 1.5 mm that synthetic atlas data does not have. This project was quoting a root-mean-square over four substructures including the thin free wall, on a harder prediction task.

`scripts/compare_beetz_metric.py` recomputes this project's numbers his way. The crisp model scores **1.75 mm mean and 1.57 mm median over his three substructures** — LV 1.49/1.37, RV 1.77/1.55, EPI 1.99/1.79, with the free wall at 2.22/1.98. That is **sub-voxel and at parity** with the published figures.

The practical consequence was a change of priorities: further reconstruction tuning was reclassified as low value, and effort moved to the disease pipeline. This document keeps the RMS numbers as the headline because RMS is the conservative statistic and is sensitive to exactly the tail errors that matter for OOD detection, but any comparison against the literature should use the mean-Chamfer figures above.

### 6.11 The largest untaken lever: a correspondence-based loss

Reading all three method papers together produced the most significant methodological finding of the project, and it arrived too late to act on.

Beetz et al. (2022), the mesh-VAE variant, trains with a plain per-vertex mean-squared error, because meshes carry vertex correspondence and no matching is needed. Schiratti, Bai, O'Regan et al. (2025), the spatio-temporal motion CVAE, also trains with MSE on corresponding points and uses Chamfer only as an evaluation metric, because their registered meshes preserve both spatial and temporal correspondence. Only Beetz et al. (2025) uses Chamfer — *because* its point clouds are sampled from raw MRI segmentations and genuinely lack correspondence.

This project's data has correspondence on both sides. The synthetic atlas clouds are generated by back-projecting PCA scores through a fixed template, so point *i* is the same anatomical vertex in every sample and in both phases — which is precisely why the region label mask can be computed once and reused. The disease clouds are biv-me output from a fixed subdivision-surface template fitted by diffeomorphic registration, with identical point counts across every frame and every patient, which is the observable signature of a shared template. Both datasets descend from the same Auckland biventricular model lineage.

The implication is that **the entire Chamfer family was adopted by inheritance rather than by necessity**, and that a per-point MSE or Huber loss — literally minimising the distance between corresponding points — is available and would be expected to reach below 2 mm, because it removes the matching ambiguity, the mean-seeking bias and the density blindness in one step.

It was not implemented, for two reasons that a successor must weigh. It requires a **decoder rewrite**: FoldingNet emits points in folding order, not ground-truth index order, so there is no correspondence to exploit at the output. And it requires confirmation from the supervisors that atlas point indices and biv-me point indices correspond to each other, not merely within each dataset. This is the single highest-value open item in the model, and it is recorded in Section 12.

### 6.12 The three-label pivot and the two production models

The supervisors' answer on the disease data (Section 4.4) forced a re-train, because a four-label model cannot be applied to three-label data. `merge_rvfw=True` was added to the dataset, the decoder was generalised to derive the substructure count from `len(m_per_sub)` rather than assuming four, `_compute_loss` was made to iterate `substructure_labels` of any length, and budgets were recomputed as **(94, 113, 147)**, giving dense outputs of 1,504, 1,808 and 2,352 points against ground truth of 1,500, 1,802 and 2,358. A smoke test (`scripts/smoke_3label.py`) and the full test suite were run before launching.

Two runs were trained in parallel, identical in every respect except beta, for the reasons in Section 3.3.

**`chamfer_crisp_3label`, beta = 0.01** (`2026-07-22_1147`, best epoch 289 of 300): **coverage 1.94 mm, precision 1.99 mm**; LV 1.58/1.60, RV 1.98/2.08, EPI 2.22/2.22; spread 99 to 101%; predicted counts matching ground truth; coverage median 1.3 mm with a 90th percentile of 2.3 mm; validation KL 151. This is the best reconstruction obtained in the project and serves the **reconstruction-error OOD channel**, where the objective is the lowest possible healthy residual floor.

**`chamfer_crisp_3label_b1`, beta = 0.1** (`2026-07-22_1149`, best epoch 232 of 273 run): **coverage 2.05 mm, precision 2.13 mm**; validation KL 87. It gives up about 0.1 mm of reconstruction for a substantially more prior-matched latent and serves the **latent-space OOD channel**, where distances must be meaningful.

Both beat the four-label `chamfer_crisp` (2.12/2.23), confirming the prediction in Section 4.4 that merging the worst-reconstructed structure into the RV would lower the headline number. Beta behaved exactly as the theory in Section 3.3 predicts: a factor of ten in beta costs about 5% of reconstruction accuracy and nearly halves the KL, from 151 to 87 nats — down substantially but far from zero, which is the healthy regime.

> These two checkpoints are the deliverable model. Everything in Section 7 is computed from them, and any future work should start from them rather than retraining.

FIG: checkpoints/2026-07-22_1147_chamfer_crisp_3label_plots/beetz_style.png | The production reconstruction model (`chamfer_crisp_3label`, beta = 0.01): predicted ES against ground-truth ES in the three-label scheme. Coverage 1.94 mm, precision 1.99 mm.

FIG: checkpoints/2026-07-22_1147_chamfer_crisp_3label_plots/recon_honest.png | The same model shown honestly: density-matched overlay, cross-sections through the ventricles, and the coverage histogram (median 1.3 mm, 90th percentile 2.3 mm). Cross-sections are the view that exposes deflation or off-surface spray, both of which are absent here.

FIG: checkpoints/2026-07-22_1147_chamfer_crisp_3label_plots/per_substructure.png | Per-substructure metrics for the production model: LV 1.58 mm, RV 1.98 mm, EPI 2.22 mm coverage, with spread ratios of 99 to 101% of the true mean radius. These three values become the per-substructure normalisation floor for the phenotype score in Section 7.5.

FIG: checkpoints/2026-07-22_1147_chamfer_crisp_3label_plots/loss_curves.png | Training curves for the production run. The reconstruction term is flat from roughly epoch 220, which is why the latent-dimension sweep in Section 6.14 was judged on OOD separation rather than on further reconstruction gains.

FIG: checkpoints/2026-07-22_1149_chamfer_crisp_3label_b1_plots/beetz_style.png | The production latent model (`chamfer_crisp_3label_b1`, beta = 0.1). Visually indistinguishable from the beta = 0.01 model at 2.05 mm coverage, but its latent carries 87 nats against 151 — the trade the beta choice is buying.

### 6.13 Are any latent dimensions collapsed? The active-units check

Beetz et al. (2022) report that of their 16 latent dimensions only 11 were active for ED, the remaining 5 having collapsed onto the prior. That raised a question that matters directly for this project's central negative result: if the latent were partially collapsed, the finding that disease is invisible in latent space (Section 7.4) could be an artefact of a degenerate latent rather than a statement about anatomy.

The metric is Beetz's equation 6, originally Burda et al. (2016). For each latent unit *u*, the **activity** A_u is the variance, across the dataset, of the encoder's posterior mean for that unit. A unit is active if A_u exceeds 0.01; a collapsed unit sits near zero, producing a posterior mean of roughly zero and a standard deviation of roughly one for every input. `scripts/latent_activity.py` computes this, along with per-dimension KL, posterior standard deviations, and two threshold-free summaries: the number of dimensions holding 90% of the activity variance, and the participation ratio (sum A)² / sum(A²).

Two implementation details matter. The script routes through the full `model(ed)` forward pass rather than calling `model.encoder(ed)` directly, so that the crisp models' input normalisation is applied. Calling the encoder on raw millimetre coordinates produces wrong latents silently; the inherited `scripts/latent_pca.py` had exactly this bug for `normalize=True` models, which is why it was deleted rather than kept. And it encodes only synthetic atlas data, so it touches no patient data.

The result is the **opposite of Beetz's**: both production models use **all 32 dimensions**, with participation ratios of 24.8 (beta = 0.01) and 25.6 (beta = 0.1), and effective dimensionality of 25 to 26 for 90% of the activity variance. The activity spectrum is nearly flat, with the leading dimension only 7 to 9 times the smallest. Posterior standard deviations are 0.006 to 0.017 at beta = 0.01, essentially a deterministic autoencoder, against 0.015 to 0.28 at beta = 0.1.

The metric validates against an independent quantity: the per-dimension KL values sum to 151.1 and 87.6 nats, matching the `val_kl` of 151 and 87 logged during training. That agreement confirms both the metric and the encoding path.

Two conclusions follow. First, **the latent-space null result in Section 7.4 is real biology, not a collapse artefact** — every dimension is carrying information, so there is no degenerate latent to blame. Second, 32 dimensions is not oversized: it sits at or below the intrinsic dimensionality of the biventricular ED manifold, which needs roughly 34 atlas PCA modes for 90% of its variance. The original question of whether to reduce the latent to Beetz's 16 is answered negatively — 16 would cut below the roughly 25 dimensions in active use.

A further observation explains why no clean "N of D" count emerges here: **beta regularises by flattening the activity spectrum, not by sparsifying it**. Raising beta from 0.01 to 0.1 increased posterior standard deviations and lowered KL but slightly *raised* the participation ratio, from 24.8 to 25.6. The isotropic prior nudges every dimension toward unit variance, equalising rather than zeroing. Collapse requires slack, and at z = 32 on this data there is none.

FIG: checkpoints/latent_activity/latent_activity_beetz_style.png | Per-dimension latent activity, sorted, in the style of Beetz et al. (2022) equation 6. Both production models use all 32 dimensions; the spectrum is nearly flat rather than showing the collapsed tail reported for their 16-dimensional latent. Generated by `scripts/plot_latent_activity_beetz.py`.

### 6.14 The latent-dimension sweep, and how to read it

Because z = 32 is capacity-limited, the elbow can only be found from above. Two further runs were added to the registry — `chamfer_crisp_3label_b1_z48` and `_z64`, identical to the beta = 0.1 production recipe except for `latent_dim` — and trained in parallel from scratch for 300 epochs. Beta = 0.1 was used rather than 0.01 because the near-autoencoder latent of the low-beta model gives a blurred and uninformative elbow.

**This result was obtained but never written up, and it is reported here for the first time.** Measured on `checkpoints/latent_activity/latent_activity.csv`:

TABLE:
| Run | latent_dim | Active units (A_u > 0.01) | Total KL (nats) |
| `2026-07-22_1149_..._b1` | 32 | 32 of 32 | 87.6 |
| `2026-08-07_1849_..._b1_z48` | 48 | 48 of 48 | 92.0 |
| `2026-08-07_1850_..._b1_z64` | 64 | 64 of 64 | 87.5 |

The two readings prepared in advance were that the active count would plateau near 35, indicating that z = 32 was well chosen, or that it would keep climbing toward 55 to 60, indicating under-parameterisation. What actually happened is neither, and the reason is the flattening behaviour identified in Section 6.13. **The threshold-based count never saturates — every dimension offered is used — but the total KL is flat at 87.5 to 92.0 nats across all three models.** The latent encodes the same quantity of information regardless of its width; the extra dimensions redistribute that information rather than adding to it.

The correct interpretation is therefore that **z = 32 is not information-limited**, and the naive reading of the active-unit count as evidence of under-parameterisation is wrong for a model whose beta flattens rather than sparsifies. Adding dimensions buys no additional encoded information, and the isotropic prior keeps spreading whatever information exists across whatever width is available.

> The decisive test was never run. Reconstruction quality on healthy data is the wrong criterion here, because a latent with more capacity that also reconstructs *diseased* ES accurately would shrink the very OOD gap the project measures. The correct criterion is healthy-versus-MVD separation from `scripts/ood_score.py`, re-run with each checkpoint. The KL evidence above predicts little change, and z = 32 should be retained until that test says otherwise. This is a half-day of work for a successor and is the cheapest open item in the project.

FIG: checkpoints/latent_activity/latent_activity_compare.png | The latent-dimension sweep: sorted per-dimension activity for z = 32, 48 and 64 at beta = 0.1. Every dimension is active at every width, but total KL is unchanged, so the additional dimensions redistribute existing information rather than encoding more. Generated by `scripts/latent_activity.py`.
PAGEBREAK

## 7. Applying the normative model to the disease cohort (Tasks 4 and 5)

Everything in this section is produced by `scripts/ood_score.py`, which reads the disease meshes through the loader of Section 4.3 and scores each patient against the two production models. That one script contains the whole of Tasks 4 and 5; Section 10.9 describes it and Section 10.11 gives the exact command behind each figure below.

### 7.1 Design: two channels, one model each

The brief asks for OOD quantification in two ways, and each is served by the model trained for it.

**Channel A, reconstruction error.** The patient's ED cloud is passed through the beta = 0.01 model to obtain the ES that a healthy heart of that geometry would have reached. Per-substructure symmetric Chamfer distance is then computed between that predicted normative ES and the patient's **actual** ES, and the score is the mean coverage RMS in millimetres. The low-beta model is used because it has the lowest healthy residual floor and therefore the best signal-to-noise ratio for abnormal motion. This channel measures **motion**: it compares where the heart went against where a healthy heart would have gone.

**Channel B, latent distance.** The patient's ED cloud is encoded by the beta = 0.1 model to its latent mean, and the score is the **Mahalanobis distance** to a Gaussian fitted to healthy ED encodings, with a ridge-regularised covariance. The high-beta model is used because its latent is regularised toward the prior, which is what makes distances in it meaningful; distances in the near-autoencoder latent of the low-beta model are not calibrated. Mahalanobis distance rather than Euclidean because the healthy latent has unequal variance and correlation across dimensions, and Mahalanobis accounts for both — it is the direct analogue of a PCA-mode deviation score, which is what the predecessor project used.

Note what channel B does **not** see. The encoder only ever receives ED, because that is the model's input and an ES cloud would itself be out of distribution for it. So channel B measures abnormality of the **resting end-diastolic shape**, while channel A measures abnormality of the **motion**. The two channels answer genuinely different questions, and Section 7.4 shows that they give genuinely different answers.

### 7.2 The reference distribution and the threshold

A raw millimetre value is not interpretable as "abnormal" on its own, so both scores are referred to a healthy distribution. 1,024 held-out synthetic healthy hearts are scored through exactly the same code path, with a fixed reference seed (20260722) so the reference and therefore every threshold is reproducible. A patient is flagged OOD if the score exceeds the healthy **95th percentile**, which is 2.75 mm for reconstruction and 9.9 for the latent Mahalanobis distance. The CSV also reports each patient's percentile against the healthy distribution, which is more informative than the binary flag.

### 7.3 Calibration: the self-test

Before touching patient data, the whole pipeline was validated with `--self-test`, which feeds healthy held-out hearts through as pseudo-patients. They land in distribution with approximately the expected 5% false-positive rate at the 95th-percentile threshold, confirming that the thresholds are calibrated and that nothing in the scoring path introduces a systematic offset. The self-test also produced an instructive case: an unusual but healthy shape that was in distribution on reconstruction yet flagged on the latent channel, demonstrating that the two channels are genuinely independent.

The self-test requires no patient data and is the right first command for a successor verifying their environment.

FIG: checkpoints/ood_selftest/recon_ood_cohort.png | Pipeline calibration. Healthy held-out hearts scored as pseudo-patients land inside the healthy reference distribution at approximately the expected 5% false-positive rate, confirming the thresholds. Produced by `scripts/ood_score.py --self-test`.

### 7.4 The main result: disease is in the motion, not the resting shape

Scoring the 24 available patients gave **24 of 24 flagged out of distribution on reconstruction error and 1 of 24 on latent distance**. On the 21-patient working cohort defined in Section 7.5, that becomes **21 of 21 on reconstruction and 0 of 21 on the latent channel**.

The reconstruction scores range from 3.06 mm (patient 215) to 6.66 mm (patient 218), with a median of 4.67 mm, against a healthy mean floor of 1.94 mm and a healthy 95th percentile of 2.75 mm. Every patient sits between the 97.1st and 99.9th healthy percentile. The latent scores range from 5.01 to 8.51 with a median of 6.30, all below the 9.9 threshold, though the whole cohort sits above the healthy median — a mild, consistent upward shift that never reaches significance at the chosen threshold.

The interpretation is direct, and it is the project's principal finding: **the disease signature in this cohort lies in the ED-to-ES motion, not in the resting end-diastolic shape.** A MAD/MVP heart at end diastole is close enough to normal that the healthy model encodes it as an ordinary heart; the abnormality appears in how it contracts. This is exactly the premise the project was built to test, and it is consistent with the clinical picture in which MAD and MVP are assessed at end systole.

Two supporting facts make the negative half of that statement credible rather than merely absent. The latent is not collapsed — all 32 dimensions are active (Section 6.13) — so there is no degenerate latent to blame. And Mahalanobis distance is affine-invariant, so the result cannot be rescued by retuning beta (Section 3.3).

One caveat applies to the positive half and is stated in full in Section 8.2: the healthy reference is synthetic, the patients are real, and some fraction of the reconstruction signal is that difference rather than disease.

FIG: checkpoints/ood_results/recon_ood_cohort.png | Reconstruction-error OOD. The healthy reference distribution (box) against each patient's score (strip). Every patient in the working cohort exceeds the healthy 95th percentile of 2.75 mm, with a cohort median of 4.67 mm.

FIG: checkpoints/ood_results/latent_ood_cohort.png | Latent-space OOD. Left, the cohort projected into the healthy latent PCA plane; right, Mahalanobis distances against the healthy reference. The cohort sits slightly above the healthy median but no patient crosses the 9.9 threshold — the resting ED shape is close to normal.

### 7.5 Cohort triage: three exclusions, and why

The per-patient figures were reviewed individually and three cases were excluded from the working cohort. The exclusions are baked into `DEFAULT_EXCLUDE` in `scripts/ood_score.py` and can be overridden with `--exclude` or `--keep-all`.

**Patient 302 — poor biv-me mesh fit.** Extreme on both channels simultaneously, with uniform inflation and a 25-degree tilt. It was the only latent-channel detection in the full cohort, which is itself diagnostic: a genuine motion abnormality should not shift the resting shape encoding that far. This is a data-quality exclusion, not a clinical one, and a successor with access to the original images should check the fit before discarding the patient permanently.

**Patient 173 — anatomical RV outflow tract outlier.** RV and epicardial errors of approximately 14.7 mm with a normal LV. The RVOT is the region the model reconstructs worst even on healthy data (Section 6.5), so an anatomically unusual outflow tract produces a large score for a reason unrelated to mitral valve disease.

**Patient 203 — exact duplicate of patient 202.** A data-handling artefact. Retaining both would double-weight one subject in any subsequent statistics.

FIG: checkpoints/ood_results/patient_302.png | Excluded case 302: poor biv-me mesh fit. Left, predicted normative ES against actual ES; centre, the actual ES coloured by per-point Chamfer error; right, the error distribution against the healthy reference. Uniform inflation and a 25-degree tilt drive both channels, which is the signature of a fitting failure rather than a motion abnormality.

FIG: checkpoints/ood_results/patient_173.png | Excluded case 173: an anatomically large right-ventricular outflow tract with a normal LV. The error localises to the region the model reconstructs worst even on healthy hearts, so the score reflects anatomy plus a known model weakness rather than disease.

### 7.6 De-confounding the substructures: the standardised phenotype score

A raw per-substructure error cannot be compared across substructures, because the healthy floors differ: LV 1.58 mm, RV 1.98 mm, EPI 2.22 mm (Section 6.12). The RV will always look worse than the LV even in a perfectly normal heart.

The fix is a **standardised ratio**: each patient's per-substructure coverage RMS divided by that substructure's healthy floor, reported in the CSV as `recon_LV_x`, `recon_RV_x` and `recon_EPI_x`, with `dominant_sub` recording the largest. A value of 2.0 means "twice the healthy residual for that structure", and the three are then directly comparable.

Across the 21-patient working cohort the dominant substructure is **RV in 11 patients, LV in 6 and epicardium in 4**. The extremes are informative: patient 218 reaches an RV ratio of 4.11 with a matching epicardial ratio of 3.44, while patient 232 reaches an LV ratio of 3.61 with a comparatively modest RV ratio of 2.67. These are two different motion phenotypes — one dominated by right-ventricular contraction abnormality, one by left-ventricular — and the split is interesting for a disease of the mitral valve, which is a left-sided structure. Whether the RV-dominant group reflects genuine right-ventricular involvement, a consequence of altered loading, or a fitting-quality gradient in the RV meshes is exactly the sort of question that should be answered against the clinical variables.

This score is the most promising untested biomarker in the project: it is per-substructure, normalised, continuous, and it separates the cohort into groups that the single headline number does not.

FIG: checkpoints/ood_results/recon_substructure_standardized.png | Standardised per-substructure phenotype. Each patient's coverage error divided by that substructure's healthy floor, so the three structures are comparable. RV-dominant in 11 patients, LV-dominant in 6, epicardium-dominant in 4.

FIG: checkpoints/ood_results/patient_218.png | The most extreme RV-dominant phenotype (patient 218): reconstruction 6.66 mm, RV ratio 4.11. The error heat map localises the discrepancy to the right ventricle, with the LV comparatively preserved.

FIG: checkpoints/ood_results/patient_232.png | An LV-dominant phenotype (patient 232): reconstruction 5.43 mm with an LV ratio of 3.61 against an RV ratio of 2.67 — the opposite pattern to Figure 28, in a cohort with a left-sided valve lesion.

### 7.7 Saturation, and what to report

The binary reconstruction flag is **saturated**: every patient is positive, so it carries no information. This is not a failure — a normative model applied to a disease cohort is expected to flag the cohort — but it means the deliverable quantity is the **continuous magnitude**, not the flag. All downstream analysis should use `recon_cover_rms`, the per-substructure ratios and the percentiles, and should treat the within-cohort ranking as the primary signal, since the ranking is unaffected by the domain-shift caveat that a threshold-crossing claim would depend on.

## 8. What was not finished

### 8.1 Task 6: correlation with the clinical variables

Task 6 was never started, because the clinical CSV describing MAD and MVP characteristics and arrhythmia outcomes was never linked to the scored cohort. Everything needed on this side of the join exists: `checkpoints/ood_results/ood_scores.csv` holds, per patient, the reconstruction magnitude, the per-substructure errors, the standardised ratios, the dominant substructure, the latent Mahalanobis distance and both percentiles.

The analysis a successor should run, in order: join on patient identifier after removing the duplicate (202/203) and the two artefact cases; test `recon_cover_rms` against arrhythmia status; test the per-substructure ratios separately, since the dominant-substructure split is the more specific hypothesis; and compare against the predecessor project's PCA modes on the same patients, which is the comparison that justifies replacing a linear model with a non-linear one. With 21 patients the study is small, so effect sizes and confidence intervals should be reported rather than threshold-crossing p-values, and any sex stratification — which mattered in the predecessor project — will not be supportable at this sample size.

### 8.2 The domain-shift control

This is the most important methodological gap in the project and it qualifies the headline result.

The healthy reference distribution is built from **synthetic atlas hearts**, while the patients are **real biv-me meshes**. The two differ in ways that have nothing to do with disease: the atlas clouds are back-projections of a truncated PCA basis and are therefore smoother than any individual real fit; the biv-me meshes carry real fitting residuals, real segmentation noise and real acquisition artefacts. Some unquantified fraction of "21 of 21 out of distribution" is that difference rather than mitral valve disease.

The control is straightforward and needs no new code: obtain a set of **real healthy cases fitted with biv-me**, push them through the identical loader, alignment and scoring path, and compare their reconstruction distribution against the patients'. The gap between real-healthy and real-diseased is the disease effect; the gap between synthetic-healthy and real-healthy is the domain shift. This requires supervisor input on data availability and was raised but not resolved.

Three results are robust regardless of how that control turns out, and should be reported as such: the **within-cohort ranking**, the **per-substructure phenotypes**, and the **latent null result** — because domain shift would, if anything, push the latent channel toward more detections, not fewer.

## 9. Results and figures that were never presented

The supervisors specifically asked for material beyond the presentation. This section collects it. Every figure named here is in the repository under `checkpoints/` and is regenerable from the script named in its caption; Section 10.11 maps every figure in this document to the script and command that produced it.

**The latent-dimension sweep (Section 6.14).** Trained, analysed, and reported here for the first time: all dimensions active at every width, total KL unchanged.

**The rotation-sensitivity analysis (Figure 6).** Produced in response to a supervisor question about whether alignment is really necessary. It demonstrates that reconstruction error grows with pose offset because the encoder is not rotation-equivariant, and therefore that the ICP step is load-bearing rather than cosmetic.

**Latent traversal of the learned modes.** Walking individual latent dimensions at fixed multiples of their standard deviation while holding the rest fixed, decoded to hearts. This is the VAE analogue of inspecting PCA modes and the main tool for asking whether the learned latent is interpretable. The comparison figure, the atlas PCA traversal (Figure 5), is the linear reference.

**The direct healthy-versus-diseased reconstruction comparison.** One healthy atlas heart and one patient, reconstructed by the same model with the same colour scale, which makes the OOD result visible without reference to any distribution or threshold.

**The beta and KL schedule diagnostic (Figure 3)**, which documents the cyclical annealing and the checkpoint-phase issue.

**The self-test calibration run (Figure 22)**, which is the evidence that the thresholds mean what they claim.

**Per-patient panels for all 24 patients**, in `checkpoints/ood_results/patient_<id>.png`. Each has three panels: the predicted normative ES overlaid on the actual ES, the actual ES coloured by per-point Chamfer error on a shared colour scale, and the error distribution against the healthy reference. These are the figures the triage decisions in Section 7.5 were based on, and only three appear in this document.

**The ES-frame verification tool**, `datasets/view_patient_frames.py`, which plots each patient's LV volume curve and lets the ES frame choice be checked interactively. Frame selection is an assumption that propagates into every downstream number, and this is how it was validated.

FIG: checkpoints/latent_activity/latent_traversal_beetz_style_z32.png | Latent traversal of the production model's learned modes: each row walks one latent dimension across fixed multiples of its standard deviation with all others held at zero. Compare with the linear atlas PCA traversal in Figure 5 — the VAE's modes need not align with the PCA modes, and inspecting them is how latent interpretability is assessed. Generated by `scripts/plot_latent_traversal_beetz.py`.

FIG: checkpoints/ood_results/healthy_vs_diseased_recon.png | The result without any distribution or threshold: a healthy atlas heart and patient 204, reconstructed by the same healthy model on the same colour scale. Top row, the ED input; bottom row, the predicted normative ES against the true ES coloured by per-point error. Generated by `scripts/plot_healthy_vs_diseased_recon.py`.

FIG: checkpoints/latent_activity/synthetic_hearts_gallery_point_cloud.png | The training distribution as point clouds, in the substructure palette used throughout: LV, RV including the free wall, and epicardium. Generated by `scripts/plot_synthetic_hearts.py`.

PAGEBREAK

## 10. Guide to the repository

The repository has been shared, and `scripts/` holds 40 files. This section exists so that it can be read without archaeology. It states what came with the upstream repository and what this project added, which files are current and which are historical, the order in which a newcomer should read the code, and — in Section 10.11 — the script and command behind every figure and number in this document.

The short orientation is this. **`scripts/` holds 26 live tools; a further 14 superseded ones sit in `scripts/legacy/`, kept as the evidence record for the experiments in Section 6 but not part of the delivered pipeline.** Three of the live scripts came from upstream; everything else was written for this project. A successor needs about eight of them in practice, and `scripts/legacy/README.md` explains why the rest were retired.

### 10.1 Layout

```
ukb-shape-vae/
├── train.py                  Trainer, training loop, experiment registry (main())
├── test.py                   original eval entry point — SUPERSEDED, see 10.10
├── configs/train_config.py   TrainConfig: every hyper-parameter, documented
├── models/                   the VAE itself (6 modules)
│   ├── vae.py                PointVAE: encoder + reparameterise + decoder + normalisation
│   ├── encoder.py            PointNet-style encoder -> mu, logvar
│   ├── decoder.py            coarse MLP + FoldingNet dense stage, per-substructure budgets
│   ├── loss.py               chamfer / DCD / density-weighted / EMD / KL / vae_loss
│   ├── schedules.py          LinearSchedule (alpha), CyclicalSchedule (beta)
│   └── blocks.py             shared ConvBlock
├── datasets/                 data in, both cohorts (10 modules)
│   ├── point_cloud_dataset.py  synthetic healthy ED/ES from the UKBB atlas
│   ├── mvd_dataset.py          THE disease loader: VTK -> aligned (4,N) ED/ES
│   ├── align.py                label-aware rigid ICP into the atlas frame
│   └── ...                     inspection, ED/ES detection, alignment QC (10.6)
├── scripts/                  26 live tools: analysis, diagnostics, figures, smoke tests
│   └── legacy/              14 superseded scripts, kept as the experiment record
├── tests/                    pytest suite, 200 collected tests
├── data/UKBRVLV.h5           the atlas — NOT in git, copy separately
├── datasets/VTK_MVD/         the disease meshes — NOT in git, gitignored
└── checkpoints/              runs and all generated output — NOT in git
```

`utils/` holds `helpers.py` (plotting helpers, `split_by_substructure`) and `structures.py` (`TrainingHistory`). `Literature_Notes/` holds the six papers and the meeting notes.

### 10.2 What was inherited and what this project added

This is the distinction that matters for attribution and for knowing where to place trust. The inherited baseline is commit **`0f10056` (25 June 2026)**, the last upstream state before any work on this project.

TABLE:
| | At baseline `0f10056` | Now | Added by this project |
| `models/` modules | 6 | 6 | 0 new files; 3 modified (`loss.py`, `decoder.py`, `vae.py`) |
| `datasets/` Python modules | 2 | 10 | 8 — the entire disease-ingestion suite |
| `scripts/` | 4 | 40 (26 live + 14 in `legacy/`) | 37 |
| `tests/` files | 13 | 13 | 0 new files; existing ones extended |
| Top-level | `train.py`, `test.py` | same | both modified |

Three inherited scripts remain: `avg_nearest_neighbor_distance.py`, `plot_point_cloud.py` and `validate_vae.py`. A fourth, `latent_pca.py`, was deleted during handover cleanup — it bypassed the input normalisation and so returned wrong latents for both production models, and its capability is covered correctly by `latent_activity.py`, `plot_latent_traversal_beetz.py` and the latent PCA that `ood_score.py` computes internally. Everything else in `scripts/` is new.

The architecture, the schedules, the dataset class, the training skeleton and the first version of `models/loss.py` — which already contained Chamfer, DCD and EMD implementations, hand-written rather than taken from a library — are upstream work. This project's changes to the VAE itself are concentrated in eight files and total roughly 750 added and 180 removed lines between `0f10056` and the production-code commit **`c73f6e6` (22 July 2026)**:

TABLE:
| File | Net change | What changed, and where it is explained |
| `train.py` | +282 | Experiment registry, caching, resume, early stopping, checkpoint-selection fix (6.2), 3-label loss iteration |
| `models/decoder.py` | +187 | Per-substructure point budgets and list outputs (6.8); substructure count derived from `len(m_per_sub)` (6.12) |
| `datasets/point_cloud_dataset.py` | +159 | In-memory cache with parallel build (5.4); `merge_rvfw` 3-label mode (4.4) |
| `models/loss.py` | +91 | `density_weighted_chamfer_distance` added (6.7); `emd_loss` made memory-safe (6.6). The production loss is the inherited plain Chamfer |
| `configs/train_config.py` | +69 | `m_per_sub`, `normalize_coords`, `merge_rvfw`, `substructure_labels`, cache and early-stopping fields |
| `models/vae.py` | +65 | Input normalisation and output rescaling (6.8) |
| `utils/helpers.py` | +70 | Loss-curve plotting fix (two auto-scaled panels) |
| `test.py` | +9 | Device selection only; otherwise unchanged and superseded |

Everything else added — all of `datasets/` except `point_cloud_dataset.py`, `scripts/ood_score.py`, the analysis and figure scripts, and the smoke tests — is new work layered on top rather than a modification of upstream code. Commits after `c73f6e6` concern disease ingestion, OOD scoring and deliverables, not the model.

### 10.3 Reading order for a newcomer

To understand the model, read six files in this order. Each is short; the whole path is under 900 lines.

- `configs/train_config.py` (148 lines) — every hyper-parameter with a docstring explaining why it has the value it has. Read this first; it is the index to everything else.
- `datasets/point_cloud_dataset.py` — where the training data comes from, and what a sample is: `(4, N)`, x/y/z plus label, ED and ES coupled.
- `models/vae.py` (120 lines) — the forward pass end to end, including the normalisation wrapper.
- `models/encoder.py` (88 lines), then `models/decoder.py` (187 lines) — note the `int` versus sequence handling of `m`, which is the source of the list-versus-tensor split that divides the analysis scripts.
- `models/loss.py` (330 lines) — read `chamfer_distance` and `kl_divergence`; the other three losses were tried and are not in production.
- `train.py`, starting at `main()` (line 481) — the experiment registry, which is the fastest way to see every configuration that was ever run and how they differ.

Then, to understand the disease side: `datasets/mvd_dataset.py` (244 lines) and `scripts/ood_score.py` (564 lines). Those two files contain the whole of Tasks 2, 4 and 5.

### 10.4 The model and training

TABLE:
| File | Contents | Status |
| `train.py` | `Trainer`; the experiment registry in `main()`; checkpointing, early stopping, TSV logging | Current |
| `configs/train_config.py` | `TrainConfig` dataclass, all fields documented | Current |
| `models/vae.py` | `PointVAE`: encode, reparameterise, decode; `normalize=True` centres and unit-scales input, rescales output to mm | Current |
| `models/encoder.py` | Shared 1-D convolutions 4 to 256 (residual) to 1024, global max-pool, mu and logvar heads | Current |
| `models/decoder.py` | Latent to coarse patch centres; FoldingNet 4x4 dense stage. `m` as `int` gives tensors, as a sequence gives per-substructure lists | Current |
| `models/loss.py` | `chamfer_distance` (production), `substructure_chamfer`, `density_aware_chamfer_distance`, `density_weighted_chamfer_distance`, `emd_loss`, `kl_divergence`, `vae_loss` | Current |
| `models/schedules.py` | `LinearSchedule` (alpha warm-up), `CyclicalSchedule` (beta, Fu et al. 2019), step and sigmoid variants | Current |
| `models/blocks.py`, `utils/` | Shared `ConvBlock`; plotting helpers, `split_by_substructure`, `TrainingHistory` | Current |

### 10.5 Healthy data

TABLE:
| File | Purpose | Status |
| `datasets/point_cloud_dataset.py` | `PointCloudDataset`: samples atlas PCA scores, back-projects to coupled ED/ES `(4, N)` pairs; `merge_rvfw` for the 3-label scheme; in-memory cache with parallel build | Current |

### 10.6 Disease-cohort ingestion (Task 2)

Written in one session on 22 July 2026 and validated case by case. The loader is the only file a successor needs to call; the rest are the inspection and quality-control tools used to build and verify it, and they remain useful whenever new patients arrive.

TABLE:
| File | Purpose | Status |
| `datasets/mvd_dataset.py` | **The loader.** `load_patient(dir, target_counts=ATLAS_COUNTS, align=True)` and `iter_patients(root)` return aligned `(4, N)` ED and ES tensors plus metadata. ED is frame 0; ES is the minimum-LV-volume frame; alignment is on by default | **Use this** |
| `datasets/align.py` | Label-aware rigid ICP onto the atlas mean; `atlas_reference()` caches the canonical mean shape. Rotation estimated from ED, applied to both phases about a shared centroid | Current |
| `datasets/detect_ed_es.py` | ED and ES frame detection (independent max/min-LV-volume check against the frame-0 convention), template-consistency check across frames and patients | Current |
| `datasets/view_patient_frames.py` | ES-frame verifier: per-frame LV volume curve, frame montage, interactive slider | Current |
| `datasets/check_alignment.py` | Per-patient rotation against the atlas plus nearest-neighbour residual before and after alignment; the alignment QC report, and the guard against a mis-oriented future export | Current |
| `datasets/orient_check_patient.py` | Before-and-after overlay PNG for one patient | Current |
| `datasets/inspect_vtk.py` | Raw VTK structure inspection: arrays, point counts, frame numbering | Current |
| `datasets/download_mvd_vtk.py` | Google Drive downloader for the cohort | Historical — the data was fetched manually |

### 10.7 Reconstruction analysis

The split that causes the most confusion: models trained with per-substructure budgets return **lists** of tensors, one per substructure, while earlier models return a stacked tensor. Scripts written before that change index `dense[:, i]` and raise on the production models. The `*_crisp_*` scripts are the ones that handle both.

TABLE:
| File | Purpose | Status |
| `scripts/analyze_crisp_run.py` | Per-substructure coverage and precision in mm, label-aware, handles list outputs. **The trustworthy metric** | **Use this** |
| `scripts/plot_crisp_run.py` | Writes `beetz_style.png`, `recon_honest.png`, `per_substructure.png`, `loss_curves.png` and `metrics.txt` into one folder. Reads the label scheme from the checkpoint | **Use this** |
| `scripts/compare_beetz_metric.py` | Recomputes a run the way Beetz et al. (2025) report it — symmetric mean Euclidean Chamfer over their three substructures — for literature comparison (6.10) | Current |
| `scripts/analyze_density_bias.py` | Correlates each point's error with its local density; separates the RV outflow tract from the RV bulk (6.5) | Current, tensor models |
| `scripts/es_autoencoder_sanity.py` | Trains ED-to-ES and ES-to-ES under an identical recipe to separate prediction difficulty from decoder capacity (6.7) | Current |
| `scripts/verify_recon.py` | Independent `torch.cdist` cross-check of the metric, plus centroids and bounding boxes — written when the metric itself was under suspicion (6.4) | Current |
| `scripts/legacy/analyze_run.py` | The original mm-metric table, for the 2026-07-16 and 2026-07-20 runs | Superseded by `analyze_crisp_run.py` |
| `scripts/legacy/plot_per_substructure.py` | Spread ratios, four-label, tensor outputs | Superseded by `plot_crisp_run.py` |
| `scripts/legacy/plot_recon_honest.py` | Density-matched overlay, cross-sections, coverage histogram | Superseded by `plot_crisp_run.py` |
| `scripts/legacy/plot_recon_beetz_style.py` | Beetz-palette render, tensor outputs | Superseded by `plot_crisp_run.py` |
| `scripts/legacy/analyze_emd_run.py`, `plot_recon_emd.py`, `check_emd_eps.py` | The EMD investigation: three-way comparison, dedicated plot, and the epsilon-convergence sweep that found eps must be about 40 at mm scale (6.6) | Legacy |
| `scripts/legacy/analyze_motion_plot.py` | Motion-magnitude context and the ED-versus-ES direction test for the latent-32 run (6.3) | Legacy |
| `scripts/plot_losses_from_tsv.py` | Regenerates `loss_curves.png` from a run's `losses.tsv` | Current utility |
| `scripts/avg_nearest_neighbor_distance.py`, `plot_point_cloud.py` | Inherited utilities: atlas point spacing, simple cloud render | Inherited |

### 10.8 Latent-space analysis

TABLE:
| File | Purpose | Status |
| `scripts/latent_activity.py` | Active units (Beetz eq. 6 / Burda et al.), per-dimension KL, posterior standard deviations, participation ratio, effective dimensionality; comparison plot across checkpoints; CSV. Routes through the full forward pass so input normalisation is applied | **Use this** |
| `scripts/plot_latent_activity_beetz.py` | The same result rendered as Beetz et al. (2022) Figure 4, activity as a percentage of the total | Current |
| `scripts/plot_latent_traversal_beetz.py` | Beetz Figure 5-style traversal: walk each latent component from -3 to +3 SD with the others at the mean, decode and render | Current |
| `scripts/plot_beta_kl_schedule.py` | The cyclical beta sawtooth from `losses.tsv` overlaid with `val_kl`, marking the phase at which `best.pt` was selected (3.4) | Current |

### 10.9 OOD scoring, and the deliverable builders

TABLE:
| File | Purpose | Status |
| `scripts/ood_score.py` | **The whole of Tasks 4 and 5**: both OOD channels, the healthy reference and thresholds, cohort triage, the standardised phenotype score, `ood_scores.csv`, the cohort figures and a panel per patient. `--self-test` validates the pipeline on healthy pseudo-patients without touching patient data | **Use this** |
| `scripts/build_presentation.py` | Regenerates the 27-slide `.pptx` with embedded figures and speaker notes | Current |
| `scripts/build_handover_doc.py` | Regenerates this document from `scripts/handover_content.md` | Current |
| `scripts/rotation_sensitivity.py` | Reconstruction error against pose offset — the evidence that the ICP step in 4.5 is load-bearing | Current |
| `scripts/plot_healthy_vs_diseased_recon.py` | Healthy atlas heart and one patient, same model, same colour scale | Current |
| `scripts/plot_synthetic_hearts.py`, `plot_synthetic_hearts_mesh.py` | Training-distribution galleries, as point clouds and as surfaces | Current |
| `scripts/plot_pca_traversal_atlas.py` | Linear PCA traversal of the atlas — the comparator for the learned latent traversal | Current |
| `scripts/plot_vae_loss_intuition.py` | The two teaching schematics for the loss terms; no data or checkpoint required | Current |

### 10.10 Smoke tests and the test suite

Nine `smoke_*.py` scripts were written, one per configuration change, each a short local run that validated the change before it was given a GPU-day on the shared machine. Three remain in `scripts/`: `smoke_3label.py` (the production path), `smoke_crisp.py` (point budgets and normalisation, which doubles as a list-aware evaluator) and `smoke_cache.py` (bit-identical caching). The other six — `smoke_new_config`, `smoke_loss_fix`, `smoke_emd`, `smoke_dwc`, `smoke_dwc_crisp` and `smoke_chamfer_crisp_rvfw5` — guard configurations that no longer exist and sit in `scripts/legacy/`. Two of the project's negative results were visible in the smoke run before the full run confirmed them, which is the argument for keeping the pattern.

`scripts/validate_vae.py` is the inherited end-to-end smoke loop: a short training run on synthetic data confirming the loss decreases.

`tests/` contains **200 collected pytest tests** across 13 files, covering blocks, encoder, decoder, losses, schedules, config, dataset, helpers, logging and the training loop. Run with `uv run pytest tests/`. One test fails on Windows because it assumes a POSIX `/tmp`.

`test.py` at the repository root is **not** part of that suite. It is the original evaluation entry point, and it is superseded for three reasons: its headline number is the raw configured loss, which changes meaning whenever the loss or the point budget changes and is therefore not comparable across runs; it selects the latest checkpoint by string sort, which picks wrongly once epoch numbers reach three digits; and it predates the list-output decoder. Use the `scripts/` tools in 10.7 instead.

### 10.11 Traceability: what produced each figure and number

Every figure in this document was regenerated from a checkpoint by one of the scripts below. Outputs land under `checkpoints/`, which is gitignored, so a successor with the checkpoints can reproduce all of them and a successor without them can see exactly what is missing.

TABLE:
| Figures | Produced by | Output location |
| 1, 2 | `scripts/plot_vae_loss_intuition.py` | `checkpoints/latent_activity/vae_*_intuition.png` |
| 3 | `scripts/plot_beta_kl_schedule.py` | `checkpoints/beta_kl_schedule.png` |
| 4, 32 | `scripts/plot_synthetic_hearts_mesh.py`, `plot_synthetic_hearts.py` | `checkpoints/latent_activity/synthetic_hearts_*.png` |
| 5 | `scripts/plot_pca_traversal_atlas.py` | `checkpoints/latent_activity/pca_traversal_atlas.png` |
| 6 | `scripts/rotation_sensitivity.py` | `checkpoints/ood_results/rotation_sensitivity.png` |
| 7, 8 | `test.py` and `scripts/legacy/analyze_run.py` (historical runs) | `checkpoints/2026-07-16_2028/`, `2026-07-20_1509/` |
| 9, 10 | `scripts/legacy/plot_per_substructure.py`, `plot_recon_honest.py` | `checkpoints/2026-07-21_1035/` |
| 11 | `scripts/legacy/plot_recon_emd.py` | `checkpoints/2026-07-21_1359_end_finetune/` |
| 12 | `scripts/legacy/plot_recon_beetz_style.py` | `checkpoints/2026-07-21_1720_dwc_finetune/` |
| 13–19 | `scripts/plot_crisp_run.py` | `checkpoints/<run>_plots/` |
| 20 | `scripts/plot_latent_activity_beetz.py` | `checkpoints/latent_activity/latent_activity_beetz_style.png` |
| 21 | `scripts/latent_activity.py` | `checkpoints/latent_activity/latent_activity_compare.png` |
| 22 | `scripts/ood_score.py --self-test` | `checkpoints/ood_selftest/` |
| 23–29 | `scripts/ood_score.py --mvd-root datasets\VTK_MVD` | `checkpoints/ood_results/` |
| 30 | `scripts/plot_latent_traversal_beetz.py` | `checkpoints/latent_activity/latent_traversal_*.png` |
| 31 | `scripts/plot_healthy_vs_diseased_recon.py` | `checkpoints/ood_results/healthy_vs_diseased_recon.png` |

The headline numbers trace the same way:

TABLE:
| Result | Produced by | Source of record |
| Coverage and precision for every run (Section 6 table) | `scripts/analyze_crisp_run.py`, `analyze_run.py` for pre-budget runs | `checkpoints/<run>_plots/metrics.txt` |
| Beetz-comparable mean Chamfer, 1.75 mm (6.10) | `scripts/compare_beetz_metric.py` | — |
| Active units and KL per dimension (6.13, 6.14) | `scripts/latent_activity.py` | `checkpoints/latent_activity/latent_activity.csv` |
| Per-patient OOD scores (Section 7, Appendix A) | `scripts/ood_score.py` | `checkpoints/ood_results/ood_scores.csv` |
| Healthy thresholds: 2.75 mm and 9.9 | `scripts/ood_score.py`, `--ref-seed 20260722`, `--n-healthy 1024` | printed and in the CSV percentiles |
| Per-epoch losses, KL, alpha and beta for every run | `train.py` | `checkpoints/<run>/losses.tsv` |

### 10.12 What is in git and what is not

Neither dataset is in version control, and neither are the trained models. A fresh clone will therefore run the tests and the schematic figures but nothing else.

TABLE:
| Not in git | Where it is | Needed for |
| `data/UKBRVLV.h5` | Copy from the atlas source or an existing working copy | All training and every healthy-reference computation |
| `datasets/VTK_MVD/` | The supervisors' shared Drive folder; gitignored deliberately | Anything involving patients |
| `checkpoints/` | The lab machine, over an sshfs mount | Every analysis script — see the warning in Section 11.3 |
| The `.pptx` and this `.docx` | Regenerable from `scripts/build_presentation.py` and `build_handover_doc.py` | — |

The two production checkpoints are the only artefacts in that list which cannot be regenerated without a GPU-day each. They should be copied into durable storage as a first step.

## 11. Reproducing the results

### 11.1 Environment

Python 3.12 or newer, dependencies managed with `uv`. The atlas file `data/UKBRVLV.h5` and the disease meshes in `datasets/VTK_MVD/` are **not** in git and must be copied in separately; Section 10.12 lists everything in that category and where it lives.

```
git clone https://github.com/Sheng-Ya/VAE_Simula
cd VAE_Simula
uv sync
```

On a Blackwell GPU (RTX 5090, sm_120) the committed cu126 PyTorch pin has no compatible kernels and fails with "no kernel image available". Change `cu126` to `cu128` in `pyproject.toml`, re-run `uv sync`, and keep that edit local (`git update-index --skip-worktree pyproject.toml`) so it does not break machines that need cu126. Verify with a real GPU operation, not just `torch.cuda.is_available()`.

### 11.2 Commands

```
# train a production model (300 epochs)
VAE_EXPERIMENT=chamfer_crisp_3label CUDA_VISIBLE_DEVICES=0 uv run python -u train.py
VAE_EXPERIMENT=chamfer_crisp_3label_b1 CUDA_VISIBLE_DEVICES=1 uv run python -u train.py

# evaluate a run
.venv\Scripts\python.exe scripts\analyze_crisp_run.py <run_dir>\best.pt
.venv\Scripts\python.exe scripts\plot_crisp_run.py    <run_dir>\best.pt

# latent diagnostics
.venv\Scripts\python.exe scripts\latent_activity.py --ckpt <run_dir>\best.pt

# OOD scoring: validate first, then score the cohort
.venv\Scripts\python.exe scripts\ood_score.py --self-test
.venv\Scripts\python.exe scripts\ood_score.py --mvd-root datasets\VTK_MVD

# regenerate the deliverables
.venv\Scripts\python.exe scripts\build_presentation.py
.venv\Scripts\python.exe scripts\build_handover_doc.py
```

### 11.3 Compute

Training was done on a shared machine with six RTX 5090 GPUs, running under `tmux` with `CUDA_VISIBLE_DEVICES` selecting a free device; a 300-epoch production run takes a few hours and two runs fit comfortably in parallel. An RTX 4060 laptop (8 GB, `batch_size = 16`) was used for smoke tests and analysis, and an L40S on the Imperial RCS cluster was used early via PBS before queue times made it impractical. Checkpoints were accessed from Windows over an sshfs mount that drops occasionally and needs remapping.

> Checkpoint availability is the most likely obstacle for a successor. The production checkpoints live on the lab machine, not in git. Copy `best.pt` and the run's saved configuration for both production runs into durable storage before anything else; every analysis script needs them and they are not regenerable without a GPU-day each.

## 12. Limitations, and what to do next

### 12.1 Limitations that qualify the results

**The healthy reference is synthetic.** The single most important caveat, described in Section 8.2. It affects the absolute OOD claim, not the within-cohort ranking.

**The synthetic training map is linear.** Both phases derive from the same PCA scores, so a linear model reconstructs healthy motion essentially perfectly and the VAE's non-linear capacity is unexercised during training. The model is justified by real-data deployment and by being the reference method, not by demonstrated superiority on its training distribution. The ES-to-ES control in Section 6.7 is the direct evidence for this.

**The cohort is small and the reconstruction flag is saturated.** Twenty-one usable patients, all positive on the binary flag. Only continuous magnitudes and rankings carry information.

**Reconstruction is at the no-rewrite ceiling of approximately 2 mm**, and the residual concentrates on thin and sparsely sampled structures, particularly the RV outflow tract. Whether that matters depends on whether those regions carry MAD/MVP signal, which is a clinical question that was never answered.

**The ES frame is defined by minimum LV cavity volume** on open endocardial surfaces. It was verified per patient, but it remains an automated choice on non-watertight meshes.

**Alignment is rigid and estimated from ED.** Non-rigid differences and any residual scale effects are absorbed into the score. Normalisation by patient height, which the supervisors use for this cohort, was never applied.

### 12.2 Recommended next steps, in priority order

**1. Run the domain-shift control (Section 8.2).** No new code, decisive for the headline claim, blocked only on obtaining real healthy biv-me cases.

**2. Complete Task 6 (Section 8.1).** The scores exist; the clinical CSV needs to be joined. Test the per-substructure standardised ratios as well as the headline magnitude, and compare against the predecessor project's PCA modes on the same patients.

**3. Settle the latent-dimension question (Section 6.14).** Re-run `ood_score.py` with the z48 and z64 checkpoints and compare healthy-versus-MVD separation. Half a day, and it closes an experiment that is currently trained but unjudged.

**4. Implement the correspondence-based loss (Section 6.11).** The largest remaining accuracy lever, requiring a decoder rewrite and a supervisor confirmation that atlas and biv-me point indices correspond. This is the natural core of a follow-on project.

**5. Extend beyond two phases.** The disease meshes contain 25 to 39 frames and only two are used. Schiratti et al. (2025) demonstrate that a spatio-temporal model over the full cycle yields motion phenogroups with differential outcomes; the data to attempt that is already in hand.

**6. Housekeeping.** `test.py` selects checkpoints by string sort and breaks past epoch 99, and `models/README.md` and `datasets/README.md` document an obsolete `vae_loss(..., recon=...)` signature. The handover cleanup already retired the rest: `latent_pca.py` deleted, 14 superseded scripts moved to `scripts/legacy/`, and the obsolete orientation check removed from `datasets/detect_ed_es.py` (4.5).

## 13. Code provenance, contributions and licensing

The repository is a fork of `ComputationalPhysiology/ukb-shape-vae`, developed at `github.com/Sheng-Ya/VAE_Simula`, to which both supervisors have been added as collaborators.

Section 10.2 gives the file-level inventory of what was inherited against what was added; this section states the same division in attribution terms. The **inherited baseline** — the last upstream state before this project's work — is commit `0f10056` (25 June 2026). It provided the `PointVAE` architecture, the PointNet encoder and folding decoder, the initial `models/loss.py` containing Chamfer, DCD and EMD implementations, the schedules, the dataset class and the training skeleton. The reconstruction loss was hand-implemented by the supervisors rather than taken from a library, and the training default was DCD at a temperature of 0.10.

The **project's contribution** to the VAE itself is concentrated in seven files, comprising the loss corrections and the density-weighted Chamfer addition, the decoder's per-substructure budget path, the input normalisation in `PointVAE`, the three-label dataset mode and caching, the expanded configuration, and the experiment registry and training-loop fixes in `train.py`. Everything else added — the `datasets/` disease-ingestion suite, `scripts/ood_score.py`, the analysis and figure scripts, the smoke tests and the test suite additions — is new work built on top of that baseline. The production-VAE code state is commit `c73f6e6` (22 July 2026); commits after it concern disease ingestion, OOD scoring and deliverables rather than the model.

Two attributions should accompany any publication. The training data derives from the UK Biobank biventricular atlas of Mauger et al. (2019), obtained through the `ukb-atlas` package and cardiacatlas.org, and must be cited accordingly. The architecture reproduces Beetz et al. (2025), with the deliberate modification that this model takes ED as input and predicts ES rather than reconstructing both phases from a concatenated input.

The repository currently carries **no licence file**, which should be resolved before any public release or publication, along with confirmation that the UK Biobank and Oslo cohort data-use terms permit the intended distribution.

## 14. References

- Achlioptas, P., Diamanti, O., Mitliagkas, I., Guibas, L. (2018). Learning representations and generative models for 3D point clouds. *ICML*. — the Chamfer-versus-EMD analysis underlying Sections 3.5 and 6.6.
- Adde, Schuijt, Vucevic, Ziegenbein. *Statistical Shape Modeling for Arrhythmic Risk in MVD.* — the PCA predecessor project, same supervisors; ED and motion modes associated with arrhythmia. `Literature_Notes/StatisticalShapeModelingForArrhythmicRiskInMVD.pdf`
- Beetz, M., Banerjee, A., Grau, V. et al. (2022). Interpretable cardiac anatomy modeling using variational mesh autoencoders. *Frontiers in Cardiovascular Medicine.* — the active-units metric of Section 6.13 and the per-vertex MSE loss of Section 6.11. `Literature_Notes/beets_2022_vae.pdf`
- Beetz, M., Banerjee, A., Li, Y., Camps, J., Rodriguez, B., Grau, V. (2025). 3D cardiac shape analysis with variational point cloud autoencoders for MI prediction and virtual heart synthesis. *Computerized Medical Imaging and Graphics.* — **the architecture this repository implements.** `Literature_Notes/vae_blanca.pdf`
- Burda, Y., Grosse, R., Salakhutdinov, R. (2016). Importance weighted autoencoders. *ICLR.* — the origin of the active-units criterion.
- Fan, H., Su, H., Guibas, L. (2017). A point set generation network for 3D object reconstruction from a single image. *CVPR.* — the mean-seeking bias behind the deflation of Section 6.4.
- Fu, H., Li, C., Liu, X., Gao, J., Celikyilmaz, A., Carin, L. (2019). Cyclical annealing schedule: a simple approach to mitigating KL vanishing. *NAACL.* — the schedule used in `models/schedules.py`.
- Groueix, T., Fisher, M., Kim, V., Russell, B., Aubry, M. (2018). AtlasNet: a Papier-Mâché approach to learning 3D surface generation. *CVPR.* — folding-decoder limitations on thin and branching structures.
- Higgins, I. et al. (2017). beta-VAE: learning basic visual concepts with a constrained variational framework. *ICLR.* — the origin of beta as a tunable weight (Section 3.3).
- Kingma, D.P., Welling, M. (2014). Auto-encoding variational Bayes. *ICLR.* — the VAE and the reparameterisation trick (Section 3.1).
- Mauger, C. et al. (2019). Right ventricular shape and function: cardiovascular magnetic resonance reference morphology and biventricular risk factor morphometrics in UK Biobank. *Journal of Cardiovascular Magnetic Resonance.* — **the source of the training atlas.** `Literature_Notes/Right ventricular shape and function_UK_Biobank.pdf`
- Monopoli, G. et al. (2025). Arrhythmic mitral valve syndrome: insights from left ventricular end-systolic shape analysis. *FIMH.* — **the clinical foundation.** `Literature_Notes/Guilia_fimh.pdf`
- Schiratti, J.-B., ..., Bai, W., O'Regan, D. (2025). 3D motion-capture of the heart uncovers signatures of human health and disease. *medRxiv.* — the motion-signature framing, MSE on corresponding points, and the full-cycle extension proposed in Section 12.2. `Literature_Notes/Declan_Wenjia_3d_motion_Capture.pdf`
- Wu, T., Pan, L., Zhang, J., Wang, T., Liu, Z., Lin, D. (2021). Density-aware Chamfer distance as a comprehensive metric for point cloud completion. *NeurIPS.* — DCD, and the temperature that must match the coordinate scale (Section 6.2).
- Yang, Y., Feng, C., Shen, Y., Tian, D. (2018). FoldingNet: point cloud auto-encoder via deep grid deformation. *CVPR.* — the decoder's folding stage.
- Yu, X., Rao, Y., Wang, Z., Liu, Z., Lu, J., Zhou, J. (2021). PoinTr: diverse point cloud completion with geometry-aware transformers. *ICCV.* — the decoder-rewrite option not taken.

PAGEBREAK

## Appendix A. Per-patient OOD scores

The 21-patient working cohort, from `checkpoints/ood_results/ood_scores.csv`. Reconstruction values are coverage RMS in millimetres against the predicted normative ES; the `_x` columns are the standardised ratios of Section 7.6 (error divided by that substructure's healthy floor). Healthy 95th-percentile thresholds: reconstruction 2.75 mm, latent Mahalanobis 9.9. Excluded: 302 (mesh fit), 173 (RVOT outlier), 203 (duplicate of 202).

TABLE:
| Patient | Recon (mm) | LV x | RV x | EPI x | Dominant | Recon pctile | Latent | Latent pctile |
| 11 | 4.23 | 2.26 | 2.13 | 2.42 | EPI | 99.3 | 5.63 | 76.1 |
| 15 | 4.69 | 2.61 | 2.80 | 2.28 | RV | 99.5 | 6.30 | 83.1 |
| 114 | 4.67 | 2.89 | 2.38 | 2.45 | LV | 99.5 | 6.05 | 80.9 |
| 163 | 5.01 | 2.52 | 3.00 | 2.56 | RV | 99.5 | 5.53 | 75.2 |
| 187 | 5.70 | 2.78 | 3.48 | 2.90 | RV | 99.9 | 5.29 | 70.8 |
| 190 | 5.88 | 2.55 | 3.89 | 2.83 | RV | 99.9 | 8.51 | 92.6 |
| 195 | 5.75 | 2.90 | 3.22 | 3.13 | RV | 99.9 | 6.68 | 85.4 |
| 198 | 3.58 | 1.83 | 2.35 | 1.61 | RV | 98.7 | 7.82 | 90.6 |
| 202 | 4.36 | 1.97 | 2.32 | 2.56 | EPI | 99.3 | 8.06 | 91.4 |
| 204 | 3.69 | 1.68 | 2.15 | 2.02 | RV | 98.7 | 7.59 | 89.9 |
| 205 | 4.54 | 2.67 | 2.50 | 2.31 | LV | 99.4 | 5.57 | 75.4 |
| 207 | 4.12 | 3.21 | 1.92 | 1.81 | LV | 99.2 | 6.86 | 86.9 |
| 208 | 4.95 | 2.72 | 2.78 | 2.57 | RV | 99.5 | 7.49 | 89.6 |
| 209 | 5.18 | 3.17 | 2.70 | 2.69 | LV | 99.6 | 7.34 | 89.3 |
| 210 | 3.78 | 1.95 | 2.00 | 2.13 | EPI | 98.7 | 6.14 | 81.7 |
| 215 | 3.06 | 1.66 | 1.56 | 1.73 | EPI | 97.1 | 5.63 | 76.1 |
| 218 | 6.66 | 3.03 | 4.11 | 3.44 | RV | 99.9 | 8.02 | 91.1 |
| 229 | 5.01 | 2.70 | 2.99 | 2.48 | RV | 99.5 | 6.03 | 80.7 |
| 231 | 3.66 | 2.10 | 1.86 | 2.01 | LV | 98.7 | 5.01 | 64.6 |
| 232 | 5.43 | 3.61 | 2.67 | 2.76 | LV | 99.8 | 7.90 | 90.8 |
| 304 | 4.02 | 2.04 | 2.34 | 2.11 | RV | 99.0 | 5.59 | 75.5 |

Cohort summary: reconstruction median 4.67 mm (range 3.06 to 6.66), all 21 above the 2.75 mm threshold; latent median 6.30 (range 5.01 to 8.51), none above the 9.9 threshold. Dominant substructure: RV in 11, LV in 6, epicardium in 4.

## Appendix B. Checkpoint index

TABLE:
| Run directory | Configuration | Use |
| `2026-07-16_2028` | DCD, latent 16, 100 epochs | Historical. `best.pt` is epoch 1 — use its last epoch checkpoint. |
| `2026-07-20_1509` | latent 32, DCD | Historical (Experiment 1). |
| `2026-07-20_2059` | `dcd_alpha` 0.004, m 128 | Historical (Experiment 2). |
| `2026-07-21_1219_cached` | plain Chamfer, cached dataset | Historical reference for the Chamfer switch. |
| `2026-07-21_1359_end_finetune` | EMD fine-tune | Reverted. |
| `2026-07-21_1720_dwc_finetune` | Density-weighted Chamfer fine-tune | Superseded. |
| `2026-07-21_1956_chamfer_crisp` | 4-label crisp, best epoch 329 | Best 4-label model; 2.12 / 2.23 mm. |
| `2026-07-22_0119_dwc_crisp` | DWC on the crisp configuration | Not adopted. |
| **`2026-07-22_1147_chamfer_crisp_3label`** | 3-label, beta 0.01, best epoch 289 | **Production — reconstruction OOD.** 1.94 / 1.99 mm, KL 151. |
| **`2026-07-22_1149_chamfer_crisp_3label_b1`** | 3-label, beta 0.1, best epoch 232 | **Production — latent OOD.** 2.05 / 2.13 mm, KL 87. |
| `2026-08-07_1849_chamfer_crisp_3label_b1_z48` | as above, latent 48 | Sweep; not judged on OOD separation. |
| `2026-08-07_1850_chamfer_crisp_3label_b1_z64` | as above, latent 64 | Sweep; not judged on OOD separation. |

Local analysis outputs sit in `checkpoints/<run>_plots/`, `checkpoints/latent_activity/`, `checkpoints/ood_results/` and `checkpoints/ood_selftest/`. All are gitignored and regenerable from the scripts named in the figure captions.

## Appendix C. Glossary

TABLE:
| Term | Meaning |
| ED / ES | End diastole (largest ventricular volume) / end systole (smallest). The model takes ED and predicts ES. |
| Pseudo-motion | The ED-to-ES shape change. Not a time-resolved trajectory — two phases only. |
| Coverage | RMS distance from each ground-truth point to its nearest predicted point. Does the prediction reach the whole true surface? |
| Precision | RMS distance from each predicted point to its nearest ground-truth point. Do predicted points lie on the surface? |
| Spread | Predicted mean radius as a percentage of the true mean radius. Detects inflation or deflation. |
| Latent code | The compressed representation, here 32 numbers per heart. |
| Posterior collapse | The latent stops carrying information; KL falls to zero and the decoder ignores the code. |
| Active unit | A latent dimension whose posterior mean varies across the dataset (variance above 0.01). |
| Beta | The weight on the KL term. Every value quoted is `beta_max`, the peak of the cyclical schedule. |
| Alpha | The weight on the dense reconstruction term relative to the coarse term; a one-time linear ramp. |
| OOD | Out of distribution — a patient whose score exceeds the healthy 95th percentile. |
| Mahalanobis distance | Distance to a Gaussian that accounts for its covariance. Affine-invariant. |
| biv-me | The biventricular model-fitting software that produced the disease meshes from CMR. |
| MAD / MVP | Mitral annular disjunction / mitral valve prolapse. |
| RVOT | Right-ventricular outflow tract; the thin tubular region the model reconstructs worst. |
