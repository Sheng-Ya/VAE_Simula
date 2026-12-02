**Theory and Final Trained Models**

SSCP 2026: Biventricular Shape and Motion Modelling with a Point-Cloud VAE

|  |  |
| --- | --- |
| **Project** | Analyzing motion signatures in valvular heart disease using biventricular shape modelling" |
| **Prepared by** | Sheng-Ya Wang |
| **Date** | September 2026 |
| **Supervisors** | Giulia Monopoli, Molly Maleckar, Nickolas Forsch (supporting: Andrew McCulloch, Joakim Sundnes) — Simula Research Laboratory, Oslo University Hospital |
| **Code** | github.com/Sheng-Ya/VAE_Simula |

**Contents**

**[[#1. Background]]**

[[#1.1 The clinical problem]]

[[#1.2 Why a variational autoencoder rather than PCA]]

[[#1.3 The six tasks of the brief, and their status]]

**[[#2. Theory: the concepts each decision depended on]]**

[[#2.1 Autoencoders and the variational extension]]

[[#2.2 The loss: reconstruction plus KL divergence]]

[[#2.3 What β is, and why it needed care here]]

[[#2.4 KL annealing, and why the cyclical form is used]]

[[#2.5 Measuring the distance between two point clouds]]

[[#2.6 The architecture]]

**[[#3. Data]]**

[[#3.1 The healthy training data is synthetic, and that is deliberate]]

[[#3.2 Substructure labels and point counts]]

[[#3.3 The disease cohort]]

[[#3.4 Decision: rigid ICP alignment of the disease meshes into the atlas frame]]

**[[#4. The model and the training infrastructure]]**

[[#4.1 Configuration]]

[[#4.2 The experiment registry]]

[[#4.3 Training loop and outputs]]

[[#4.4 Dataset caching]]

**[[#5. The chronology of experiments tried]]**

[[#5.1 The first trained model]]

[[#5.2 Experiment 1: widening the latent, a negative result that located two real bugs]]

[[#5.3 Experiment 2: rescaling the loss]]

[[#5.4 Experiment 3: the deflated heart, and the switch to plain Chamfer]]

[[#5.5 The residual failure: thin and sparsely sampled regions]]

[[#5.6 EMD: a principled fix that failed for a diagnosable reason]]

[[#5.7 Density-weighted Chamfer, and the check that identified the real constraint]]

[[#5.8 The crisp model: three levers applied at once]]

[[#5.9 The largest untaken lever: a correspondence-based loss]]

[[#5.10 The three-label pivot and the two production models]]

[[#5.11 Are any latent dimensions collapsed? The active-units check]]

[[#5.12 The latent-dimension sweep]]

**[[#6. References]]**

# 1. Background

## 1.1 The clinical problem

Mitral annular disjunction (MAD) and mitral valve prolapse (MVP) are increasingly recognised as a cause of ventricular arrhythmia in patients who have no other apparent structural heart disease. The mechanistic hypothesis is that abnormal traction on the mitral annulus and the adjacent basal myocardium produces localised mechanical stress, regional remodelling and, eventually, an arrhythmogenic substrate. Because the annulus and the basal wall move most during systole, the abnormality is expected to be visible in how the ventricle contracts, not only in how it looks at rest.

Monopoli et al. \[1] built left-ventricular point clouds from short-axis CMR in 97 MAD patients from the Oslo ProCardio cohort, 75% of whom also had MVP, and applied principal component analysis to the end-systolic (ES) shapes. Of 66 patients without arrhythmia and 31 with documented arrhythmia, mode M3, skewing and tilt with basal curling, accounting for 16% of shape variance, was significantly associated with arrhythmia (p = 0.04), and M2 with non-sustained ventricular tachycardia (p = 0.01). ES was analysed because MAD and MVP are clinically assessed at ES.

A Simula 2025 project group extended that analysis from static ES shape to end-diastolic (ED) geometry and to systolic motion, defined as the ES-minus-ED displacement, in 91 MVP/MAD patients. ED modes M1 (size) and M2 (sphericity), and motion modes M3 (circumferential contraction) and M6 (regional wall displacement), were associated with arrhythmia, with sex stratification adding further associations.

## 1.2 Why a variational autoencoder rather than PCA

The project brief replaces PCA with a non-linear model. PCA is the standard statistical shape modelling tool in cardiac analysis because its modes are interpretable, but it has four limitations: It captures only linear relationships; does not necessarily preserve local structure in the transformed space; is sensitive to outliers and missing values; and requires vertex connectivity shared across the entire dataset.

A point-cloud variational autoencoder relaxes the correspondence requirement and its encoder and decoder are non-linear, so it can represent shape variation that PCA cannot capture.

**Goal:** train on healthy ED to ES wall motion, apply the trained model to mitral valve disease, and look at reconstruction error and the latent space, with the hypothesis that where a healthy model fails on a diseased heart is itself the diagnostic signal.

The discrepancy against the ES it actually reached is the out-of-distribution (OOD) signal. The model takes **ED only as input and predicts ES**, so its error reflects abnormal *motion*, enabling the study of motion signatures.

## 1.3 The six tasks of the brief, and their status

| **#** | **Task**                                                                       | **Status**                                    | **Where**                                  |
| ----- | ------------------------------------------------------------------------------ | --------------------------------------------- | ------------------------------------------ |
| 1     | Generate synthetic healthy BiV point clouds (ED-GT, ES-GT) from the UKBB atlas | Complete                                      | datasets/point_cloud_dataset.py            |
| 2     | Derive MVD point clouds (ED-GT-MVD, ES-GT-MVD) from Oslo CMR via biv-me        | Complete (meshes supplied pre-fitted)         | datasets/mvd_dataset.py, datasets/align.py |
| 3     | Train the healthy point-cloud VAE, ED input, ES prediction                     | Complete, two production models               | train.py, models/                          |
| 4     | Apply the healthy model to MVD: ED-GT-MVD to ES-SYN-MVD                        | Complete                                      | scripts/ood_score.py                       |
| 5     | Quantify OOD by latent deviation and by reconstruction error                   | Complete                                      | scripts/ood_score.py                       |
| 6     | Relate the OOD metrics to clinical MAD/MVP characteristics                     | **Not done here** — clinical CSV never linked |                                            |

# 2. Theory: the concepts each decision depended on

## 2.1 Autoencoders and the variational extension

An autoencoder consists of an encoder compressing an input into a low-dimensional vector, the latent code; and a decoder expanding that code back into the input space. Training minimises the discrepancy between the input and its reconstruction. With 5,660 three-dimensional points compressed to 32 numbers, the model must discover the small number of degrees of freedom along which hearts differ.

A plain autoencoder has no constraint on the geometry of its latent space, so a point sampled between two training hearts need not decode to anything anatomically plausible, and distances in the latent space carry no calibrated meaning. A variational autoencoder makes the encoder output a *distribution* rather than a point: for each input it produces a mean vector and a variance vector, defining a Gaussian, and the decoder is trained on samples drawn from that Gaussian. A second loss term pulls every one of those per-input Gaussians toward a common prior, the standard normal.

During training, the model expresses a latent sample as z = μ + σ * ϵ where ϵ is independent random noise. For each forward pass, backpropagation treats ϵ as a constant, allowing the reconstruction-loss gradient to update μ and σ. During evaluation, the model instead uses z = μ, removing latent-sampling variation and making the OOD scores reproducible.

## 2.2 The loss: reconstruction plus KL divergence

`L_total  =  L_reconstruction  +  β * L_KL`       (eq 1)

The first term is the reconstruction error between the predicted and true ES cloud. The second is the Kullback-Leibler divergence from each input’s posterior to the standard normal prior. Implemented in models/loss.py as kl_divergence.

![[Figure_01.png]]

**Figure 1.** Reconstruction error under nearest-neighbour (Chamfer) matching, for a good and a poor reconstruction. Schematic, generated by scripts/plot_vae_loss_intuition.py.

![[Figure_02.png]]

**Figure 2.** Increasing β in the KL loss term pulls the latent codes toward the prior N(0, I): the latent goes from scattered off-prior islands with gaps between them to a smooth blob that fills the prior. Schematic, generated by scripts/plot_vae_loss_intuition.py.

## 2.3 What β is, and why it needed care here

β is the scalar weight on the KL term. Increasing β pushes each encoded distribution close to the standard-normal prior, usually reducing the observed KL, but worsening reconstruction accuracy. If β is too high, the KL may approach zero and posterior collapse can occur where the encoder ignores the input maps everything close to the prior. Decreasing β prioritises low reconstruction error at the expense of agreeing with the standard-normal, with β = 0 reducing the model to an ordinary autoencoder.

β's magnitude depends on the reconstruction loss units. We used Chamfer distance on coordinates in millimetres, so using mean squared error gives units of squared millimetres. The practical rule used in this project was to choose β from the ratio in *eq 1*: β is approximately L_reconstruction/L_KL, so that the two contributions to L_total are of comparable magnitude. With K around 150 during training and R in the range 30 to 50, β = 0.1 was a suitable starting value and was comparable to Beetz et al. \[2], where β = 0.2 was used.

**Two models were trained, identical except for βmax**. βmax = 0.01 to minimise reconstruction error and β = 0.1 to promote latent space regularisation

The latent OOD score is a Mahalanobis distance, which measures how far a patient’s latent vector lies from the healthy mean while accounting for the variance and correlations of the latent dimensions. It was used because latent coordinates may have arbitrary scales and correlations. Unlike Euclidean distance, Mahalanobis distance is invariant to rescaling and rotation, so the score reflects abnormality relative to the healthy distribution rather than the chosen latent coordinate system.

## 2.4 KL annealing, and why the cyclical form is used

The current code uses cyclic KL annealing. Unlike monotonic annealing, which gradually increases β after initially prioritising reconstruction, cyclic annealing periodically resets β to a low value. These low-β phases allow the encoder to re-emphasise reconstruction and recover input information that may have been discouraged when β was high. As β increases again, the model can then determine whether this information can be retained within a regularised latent space, rather than permanently suppressing latent dimensions that previously became too costly to use.

In this repository, from CyclicalSchedule in models/schedules.py, driven by epoch with cycle_steps = 25, β ramps over ~12 epochs, holds for ~13, resets, and repeats for ~12 cycles across a 300-epoch run.

![[Figure_03.png]]

**Figure 3.** The cyclical KL schedule at β = 0.1. The sawtooth is β over epochs, overlaid with the logged validation KL; Generated by scripts/plot_β_kl_schedule.py.

## 2.5 Measuring the distance between two point clouds

A point cloud has no vertex ordering, so reconstruction error cannot be a simple per-point difference unless the two clouds are in correspondence. Four losses were implemented and tried; all live in models/loss.py.

**Chamfer distance** matches every point to its nearest neighbour in the other cloud and averages the squared distances, symmetrically in both directions. It is cheap, robust, and has no scale parameter. Insensitive to point density, predictions can collapse and clump toward the interior of a shape.

**Density-AWARE Chamfer distance** (DCD) modifies Chamfer to discourage predicted points clumping. However, unlike Chamfer, its penalty saturates beyond a set distance, so larger errors become nearly indistinguishable and provide little additional learning. Thus, this distance must match the coordinate scale.

**Earth mover's distance** (EMD) finds the lowest-cost global assignment between the predicted and ground truth (GT) point clouds. With equal-sized clouds, exact EMD approaches one-to-one matching. The repository uses Sinkhorn optimal transport for softer approximation that can also handle unequal point counts.

**Density-WEIGHTED Chamfer distance** was developed for this project to reduce Chamfer’s bias towards densely sampled regions. It increases the contribution of sparsely sampled GT points, particularly the RV outflow tract. Later merging of the RVFW into the RV removed the need to target the RVFW separately.

## 2.6 The architecture

The model in models/vae.py mirrors the multi-class point VAE of Beetz et al. \[2].

The **encoder** (models/encoder.py) follows a PointNet-style architecture. Each point is processed independently using shared 1-D convolutions, expanding the four input features (x, y, z, and substructure label) to 256 features, with a residual projection, and then to 1024. A global max-pool combines information across all points into a single fixed-length vector. Two linear layers then map this vector to the latent mean and log-variance. Because max-pooling is independent of point order and point count, the encoder can directly accept disease meshes with different numbers of points from the atlas.

The **decoder** (models/decoder.py) uses a two-stage FoldingNet-style architecture (Yang et al. \[3]). An MLP takes the latent vector as input and maps this to *m* coarse patch centres for each substructure to give a rough outline of the reconstructed shape. A 4×4 grid is then attached to each centre and deformed into a local surface patch, producing *m* × 16 output points per substructure. This encourages locally smooth, continuous surfaces rather than predicting each point independently.

# 3. Data

## 3.1 The healthy training data is synthetic, and that is deliberate

Training uses the UK Biobank biventricular atlas of Mauger et al. \[4]: 4,329 CMR studies, fitted by registration to a shared template at ED and ES, with a 630-subject no-risk reference subgroup. The atlas is distributed as principal component modes and is stored here as data/UKBRVLV.h5 (ukb-atlas package).

datasets/point_cloud_dataset.py independently samples each PCA mode and back-projects the resulting score vector through ukb.atlas.generate_points to obtain a matched ED and ES pair. Both phases are generated from the *same* score vector, so the ED and ES shape are paired and belong to the same virtual subject. The dataset therefore supplies an effectively unlimited number of anatomically plausible healthy hearts, and dataset_length controls how many are drawn per epoch.

Issue raised: The atlas ED-to-ES map is **linear** because both phases come from the same PCA scores, so a linear model reconstructs healthy motion essentially perfectly, and the VAE's non-linear capacity is unexercised.

Each sample is a (4, N) tensor: three coordinate channels in millimetres plus a substructure label channel. Valve labels 5 to 8 are dropped, leaving ~5,660 structural points per heart.

![[Figure_04.png]]

**Figure 4.** A gallery of synthetic healthy hearts drawn from the atlas, rendered as surfaces. Each is a PCA score vector back-projected through ukb.atlas.generate_points; this is the training distribution the normative model sees. Generated by scripts/plot_synthetic_hearts_mesh.py.

![[Figure_05.png]]

**Figure 5.** The linear shape space underlying the UKBB atlas training data: PCA modes at -3, 0 and +3 population standard deviations. Generated by scripts/plot_pca_traversal_atlas.py.

## 3.2 Substructure labels and point counts

| **Label** | **Structure** | **Atlas points** | **After the 3-label merge** |
| --- | --- | --- | --- |
| 1 | LV endocardium | 1500 | 1500 (LV) |
| 2 | RV endocardium | 1724 | 1802 (RV, including RVFW) |
| 3 | RV free wall | 78 | merged into label 2 |
| 4 | Epicardium | 2358 | 2358, relabelled 3 |

## 3.3 The disease cohort

The Oslo MVD cohort was supplied as VTK surface meshes already biv-me fitted datasets/mvd_dataset.py.

Each patient contains three structures across 25–39 cardiac-cycle frames: LV endocardium (1,572 points), RV endocardium (1,956 points, including RVFW), and epicardium (2,502 points). Point counts are identical across frames and patients, confirming a biv-me template with within- and cross-patient point correspondence.

**ED is frame 0** while **ES is the frame of minimum LV cavity volume**. A convex-hull calculation was used as a cross-check. datasets/view_patient_frames.py verifies this per patient, plotting the per-frame LV volume curve and rendering a montage of frames.

## 3.4 Decision: rigid ICP alignment of the disease meshes into the atlas frame

Rigid alignment is necessary before OOD scoring because the synthetic atlas hearts were generated in the same reference frame, with sample-to-sample rotation spread about 0.5 degrees, whereas the MVD meshes are rotated by approximately 3–20° in patient/scanner coordinates. Without correction, pose alone inflates reconstruction error, where rotating a healthy heart by 20° produces an error of 4.9 mm, overlapping the observed disease range of 3.06–6.66 mm (Figure 6).

The fix is a rigid ICP (iterative closest point) rotation of each patient onto the cached atlas mean shape (datasets/align.py, load_patient(..., align=True)). The rotation is estimated from the ED frame and applied to both ED and ES about a shared centroid so that their motion is preserved.

Translation and global scale are handled internally by PointVAE(normalize=True) and the alignment is verified with datasets/check_alignment.py. datasets/orient_check_patient.py, which renders the same check visually for one patient, before and after.

Future work: Consider non-rigid rotation

![[Figure_06.png]]

**Figure 6. Effect of misalignment.** Rigid rotation of healthy hearts by a known angle increases reconstruction error from 1.75 mm when aligned to 4.9 mm at 20° and 8.78 mm at 45°. The shaded band shows the 3–20° offsets observed in the biv-me meshes. Generated by scripts/rotation_sensitivity.py

# 4. The model and the training infrastructure

## 4.1 Configuration

Hyper-parameter changed between experiments lives in the TrainConfig dataclass in configs/train_config.py.

## 4.2 The experiment registry

train.py's main() stores reproducible training recipes as overrides to a shared base configuration. The configuration is selected using VAE_EXPERIMENT, allowing different experiments to run reproducibly without editing the source. For example, the default is the production reconstruction model, chamfer_crisp_3label, and to run it on GPU 0:

VAE_EXPERIMENT=chamfer_crisp_3label CUDA_VISIBLE_DEVICES=0 uv run python -u train.py

Or just:

`uv run python -u train.py`

## 4.3 Training loop and outputs

Trainer in train.py has separate encoder and decoder learning rates and early stopping on validation reconstruction. Each run writes to checkpoints/\<timestamp>\_\<run_tag>/ and produces losses.tsv (per-epoch train and validation reconstruction, KL, alpha and β), best.pt, and periodic checkpoint_epoch_*.pt. Saved checkpoint carry its own configuration.

## 4.4 Dataset caching

The atlas back-projection is CPU-bound and was the training bottleneck: roughly 70 seconds per epoch with the GPU near idle. Setting cache=True precomputes the whole epoch's dataset once and holds it in memory, after which epochs are GPU-bound; 100 epochs fell from about 1 hour 43 minutes to about 16 minutes.

# 5. The chronology of experiments tried

All millimetre metrics come from scripts/analyze_crisp_run.py. They are computed on held-out synthetic hearts.

**Coverage** is the root-mean-square distance from each GT point to its nearest predicted point, in millimetres; **Precision** is the reverse direction, from each predicted point to its nearest ground-truth point.

| **#** | **Run / experiment** | **Key change** | **Coverage** | **Precision** | **Verdict** |
| --- | --- | --- | --- | --- | --- |
| 0 | 2026-07-16_2028 | First full training run, DCD, latent 16 | 7.17 | 5.54 | Baseline |
| 1 | 2026-07-20_1509 | latent 16 to 32 | 8.80 | 5.91 | Not adopted: worse |
| 2 | 2026-07-20_2059 | dcd_alpha 0.10 to 0.004, m 256 to 128, encoder LR | 6.84 | 5.20 | Improvement |
| 3 | 2026-07-21_1035 / _1219_cached | DCD to plain Chamfer | 2.62 | 3.40 | **Adopted: the single largest improvement:** resolved deflation |
| 4 | 2026-07-21_1359_emd_finetune | EMD fine-tune | 3.85 | — | Reverted — regressed |
| 5 | 2026-07-21_1720_dwc_finetune | Density-weighted Chamfer fine-tune | 2.59 | 3.32 | Minor improvement compared to 3. |
| 6 | 2026-07-21_1956_chamfer_crisp | Long training + point budgets + normalisation | 2.12 | 2.23 | **Adopted: best 4-label model:** substructure point budget |
| 7 | 2026-07-22_1147_chamfer_crisp_3label | 3-label merge, β 0.01 | **1.94** | **1.99** | **Final: reconstruction OOD channel** |
| 8 | 2026-07-22_1149_..._3label_b1 | 3-label merge, β 0.1 | 2.05 | 2.13 | **Final: latent OOD channel** |
| 9 | 2026-08-07_1849_..._b1_z48 | latent 32 to 48 | — | — | Sweep; see Section 5.12 |
| 10 | 2026-08-07_1850_..._b1_z64 | latent 32 to 64 | — | — | Sweep; see Section 5.12 |

## 5.1 The first trained model

The first full run (checkpoints/2026-07-16_2028, latent 16, DCD loss, 100 epochs) established that the pipeline worked end to end. It was nonetheless clearly under-fitted.

![[Figure_07.png]]

**Figure 7.** The first trained model. The prediction recovers the gross biventricular form but is visibly diffuse.

## 5.2 Experiment 1: widening the latent, a negative result that located two real bugs

The latent was widened from 16 to 32 dimensions. The encoder learning rate was also raised and early stopping added. The result was **marginally worse**.

Diagnosis found two distinct causes.

**Cause 1 — the DCD error was mis-scaled for millimetre coordinates.** The DCD penalty saturates with distance and the weighting term (\\exp(-a d^2)) was effectively zero beyond ~7 mm. The RV coverage error was ~15 mm, giving the optimiser little signal to improve the worst-reconstructed region.

**Cause 2 — the decoder over-generated points** 4,096 points were emitted per substructure against GT counts of 1,500 (LV), 1,724 (RV), 78 (RVFW) and 2,358 (EPI). Surplus points had nowhere to go but off the surface, giving poor precision and the diffuse appearance is.

![[Figure_08.png]]

**Figure 8.** Experiment 1 (latent 32). Widening the bottleneck did not sharpen anything, which is the evidence that ruled out capacity and redirected the investigation to the loss and the decoder.

## 5.3 Experiment 2: rescaling the loss

Three changes were made together: **Address Cause 1**: dcd_alpha from 0.10 → **0.004**, which keeps the distance term active out to roughly 30 mm; **Address Cause 2**: the coarse patch count m from 256 to 128 (expanding to a 4x4 patch gives 2048 rather than 4096 points per substructure, halving the over-generation); and the encoder learning rate from 1e-4 to 1e-3, since it had been ten times below the decoder's learning rate. In retrospect, setting 2048 points per substructure is too high, so later experiments will set a per-substructure point budget for the decoder rather than one global count.

## 5.4 Experiment 3: the deflated heart, and the switch to plain Chamfer

Inspection of the Experiment 2 reconstructions showed **systematic radial shrinkage.** Relative to the GT mean radius (100%), the reconstructed radii were 97% for the RVFW, 69% for the LV, 60% for the RV and 83% for the epicardium. The model therefore produced a deflated heart, worst in the RV cavity.

The cause is the mean-seeking bias of Chamfer-family losses. Delaying DCD’s saturation for distant errors to address **Cause 1** weakened its near-surface gradient and allowed predictions to shrink inward. Rather than further tuning a bounded loss, the loss was switched to **plain Chamfer** (recon_loss = "chamfer").

![[Figure_09.png]]

**Figure 9.** Per-substructure spread ratios after the switch to plain Chamfer. The deflated-heart failure is resolved.

## 5.5 The residual failure: thin and sparsely sampled regions

With deflation resolved, the remaining visible error concentrated in two places: the **right-ventricular outflow tract** toward the pulmonary valve (Figure 9: RV endo), and the thin RV free-wall sheet (Figure 9: RVFW).

Two reasons. 1. Chamfer is a mean over points with no correspondence, so densely sampled regions dominate the gradient and the optimiser spends its point budget where the points are and can cluster. 2. FoldingNet's 2-D grid cannot fold cleanly into thin tubes, high curvature or branching topology.

## 5.6 EMD: a principled fix that failed for a diagnosable reason

EMD was tried to force match the prediction to cover the true point distribution rather than concentrating on its dense regions. emd_loss was rewritten to solve memory exhaustion under no_grad. The default entropy regularisation of 0.05 did not converge at millimetre scale so a sweep from scripts/check_emd_eps.py determined emd_eps ≈ 40 was appropriate.

Retrospectively, EMD was tested under incorrect per-substructure point counts, causing severe density mismatch and poor coverage (2.62 to 3.85 mm), so the result was reverted. Although point counts were later corrected, EMD was not retested; thus, this experiment does not establish that EMD itself was unsuitable.

![[Figure_10.png]]

**Figure 10.** The EMD fine-tune, reverted. Coverage regressed from 2.62 mm to 3.85 mm.

## 5.7 Density-weighted Chamfer, and the check that identified the real constraint

density_weighted_chamfer_distance was implemented (Section 2.5) to increase the weighting of sparsely sampled GT points, particularly the RV outflow tract. A fine-tune from the Chamfer best (2026-07-21_1720_dwc_finetune) produced mild improvement (mean coverage from 2.62 to 2.59 mm).

Later merging of the RVFW into the RV removed the need to target the RVFW or use this loss.

## 5.8 The crisp model: three levers applied at once

**Lever 1: train roughly an order of magnitude longer.** The Chamfer loss was still descending at epoch 100. Beetz et al. \[2] train for approximately 300,000 gradient steps, about 50 times this project's budget at the time. dataset_length was raised to 16,384 and n_epochs to 400, giving roughly 92,000 steps. A larger per-epoch sample also guards against overfitting, since every sample is freshly generated.

**Lever 2: per-substructure point budgets.** This is the direct fix for over-generation. Rather than 2,048 points per substructure, point budgets were set at approximately the GT count divided by 16: (94, 108, 8, 147).

**Lever 3: input coordinate normalisation.** FoldingNet’s folding grid is designed for coordinates near \[-1,1], whereas the cardiac point clouds use values of millimetres, making optimisation poorly conditioned. PointVAE(normalize=True) centres each ED cloud and scales it to unit radius while it passes through the model, then transforms the predicted ES back to the original scale. The model therefore learns at its intended coordinate scale while reconstruction error remains in mm².

The combined run (2026-07-21_1956_chamfer_crisp, best at epoch 329) produced the best 4-label model.

![[Figure_11.png]]

**Figure 11.** The crisp model: long training plus per-substructure point budgets plus coordinate normalisation. Coverage 2.12 mm, precision 2.23 mm.

## 5.9 The largest untaken lever: a correspondence-based loss

**Future experiments to try:** Future work could replace FoldingNet with a correspondence-preserving decoder and train it using per-vertex MSE or Huber loss. Beetz et al. \[5] and Schiratti et al. \[6] used MSE because their registered template meshes preserved anatomical vertex identity, whereas Beetz et al. \[2] used Chamfer because its raw-MRI point clouds were unordered. This project’s atlas and biv-me data appear to preserve correspondence, but FoldingNet outputs points by unfolding grids around learned patch centres, so their order reflects the generated patches rather than known anatomical vertices. Exploiting correspondence therefore requires a decoder that predicts one ordered coordinate or displacement per template vertex.

## 5.10 The three-label pivot and the two production models

Because the disease meshes combine the RV free wall with the RV, **the four-label atlas data were converted to the same three-label structure and the model was retrained**. Setting merge_rvfw=True relabelled the structures; revised patch budgets produced 1,504, 1,808 and 2,352 points (must be factors of 16), closely matching the three GT structures of 1,500, 1,802 and 2,358.

Two runs were trained in parallel, identical in every respect except β, for the reasons in Section 2.3.

**\`chamfer\_crisp\_3label\`, β = 0.01** (2026-07-22_1147, best epoch 289 of 300): **coverage 1.94 mm, precision 1.99 mm**. This is the best reconstruction obtained in the project and serves the **reconstruction-error OOD channel**, where the objective is the lowest possible healthy residual floor.

**\`chamfer\_crisp\_3label\_b1\`, β = 0.1** (2026-07-22_1149, best epoch 232 of 273 run): **coverage 2.05 mm, precision 2.13 mm**. It gives up about 0.1 mm of reconstruction for a substantially more prior-matched latent and serves the **latent-space OOD channel**, where distances must be meaningful.

These two checkpoints are the deliverable model. The analyses that follow use them, and any future work should start from them rather than retraining.

![[Figure_12.png]]

**Figure 12.** chamfer_crisp_3label, β = 0.01: predicted ES against GT ES in the three-label scheme. Coverage 1.94 mm, precision 1.99 mm.

![[Figure_13.png]]

**Figure 13.** Density-matched overlay, cross-sections through the ventricles, and the coverage histogram.

![[Figure_14.png]]

**Figure 14.** Training curves. The reconstruction term is flat from roughly epoch 220

![[Figure_15.png]]

**Figure 15.** chamfer_crisp_3label_b1, β = 0.1. Visually indistinguishable from the β = 0.01 model at 2.05 mm coverage, but its latent carries 87 nats against 151.

## 5.11 Are any latent dimensions collapsed? The active-units check

For each latent unit *u*, the **activity** Au is the variance, across the dataset, of the encoder's posterior mean for that unit. A unit is active if Au exceeds 0.01; a collapsed unit sits near zero, producing a posterior mean of roughly zero and a standard deviation of roughly one for every input (the standard normal prior) (Burda et al. \[7]). scripts/latent_activity.py computes this, along with KL, posterior standard deviations, the number of dimensions holding 90% of the activity variance, and the participation ratio (sum A)² / sum(A²), which estimates the effective number of latent dimensions carrying substantial activity.

Beetz et al. \[5] report that of their 16 latent dimensions only 11 were active for ED, the remaining 5 having collapsed onto the prior. In our study, all 32 dimensions were active at β = 0.01 and β = 0.1, with roughly 25–26 needed to represent 90% of the total variation.  At β = 0.01, small posterior SDs made the model almost deterministic and increasing β to 0.1 reduced the KL from 151 to 87 without switching dimensions off (no collapse). **β regularises by flattening the activity spectrum, not by sparsifying it.**

## 5.12 The latent-dimension sweep

Two further runs: chamfer_crisp_3label_b1_z48 and _z64, identical to the β = 0.1 except for latent_dim.

The image is a bar chart illustrating the percentage of total activity in a latent space across various dimensions, sorted in descending order, for different parameter values (ￃﾟ) and effectiveness (eff. dim) at specific percentages.  AI-generated content may be incorrect.

![[Figure_16.png]]

**Figure 16.** Per-dimension latent activity, sorted, in the style of Beetz et al. \[5] equation 6. Both production models use all 32 dimensions; the spectrum is nearly flat rather than showing the collapsed tail reported for their 16-dimensional latent. Generated by scripts/plot_latent_activity_beetz.py.

From checkpoints/latent_activity/latent_activity.csv:

| **Run** | **latent\_dim** | **Active units (Au > 0.01)** | **Total KL (nats)** |
| --- | --- | --- | --- |
| 2026-07-22_1149_..._b1 | 32 | 32 of 32 | 87.6 |
| 2026-08-07_1849_..._b1_z48 | 48 | 48 of 48 | 92.0 |
| 2026-08-07_1850_..._b1_z64 | 64 | 64 of 64 | 87.5 |

**The threshold-based count never saturates.** All three models encode roughly the same amount of information (KL: 87.5~92.0 nats), even though every latent dimension is active. Wider latent spaces therefore spread the same information across more dimensions rather than capturing more information.

**z = 32 is not information limited**. Analysing Au and reconstruction quality on healthy data is misleading here because a larger latent space might reconstruct diseased hearts better and weaken the OOD signal.

Future work: Check healthy-versus-MVD separation from scripts/ood_score.py rather than reconstruction quality. The KL evidence above predicts little change, and z = 32 should be retained until that test says otherwise.

# 6. References

\[1] Monopoli G, Sadeghinia MJ, Aabel EW, et al. Arrhythmic mitral valve syndrome: insights from left ventricular end-systolic shape analysis. In: Functional Imaging and Modeling of the Heart. Lecture Notes in Computer Science, vol. 15672. Springer; 2025:26–36. doi:10.1007/978-3-031-94559-5_3.

\[2] Beetz M, Banerjee A, Li Y, Camps J, Rodriguez B, Grau V. 3D cardiac shape analysis with variational point cloud autoencoders for myocardial infarction prediction and virtual heart synthesis. Computerized Medical Imaging and Graphics. 2025;124:102587. doi:10.1016/j.compmedimag.2025.102587.

\[3] Yang Y, Feng C, Shen Y, Tian D. FoldingNet: point cloud auto-encoder via deep grid deformation. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2018:206–215.

\[4] Mauger C, Gilbert K, Lee AM, et al. Right ventricular shape and function: cardiovascular magnetic resonance reference morphology and biventricular risk factor morphometrics in UK Biobank. Journal of Cardiovascular Magnetic Resonance. 2019;21:41. doi:10.1186/s12968-019-0551-6.

\[5] Beetz M, Corral Acero J, Banerjee A, et al. Interpretable cardiac anatomy modeling using variational mesh autoencoders. Frontiers in Cardiovascular Medicine. 2022;9:983868. doi:10.3389/fcvm.2022.983868.

\[6] Schiratti P-R, Kalaie S, Zheng J, et al. Four-dimensional left ventricular motion clustering reveals cardiovascular phenotypes at population scale. Scientific Reports. 2026;16:26725. doi:10.1038/s41598-026-56151-y.

\[7] Burda Y, Grosse RB, Salakhutdinov R. Importance Weighted Autoencoders. International Conference on Learning Representations; 2016. arXiv:1509.00519.
