**Analysing the Diseased Cohort**

SSCP 2026: Biventricular Shape and Motion Modelling with a Point-Cloud VAE

|  |  |
| --- | --- |
| **Project** | Analyzing motion signatures in valvular heart disease using biventricular shape modelling" |
| **Prepared by** | Sheng-Ya Wang |
| **Date** | September 2026 |
| **Supervisors** | Giulia Monopoli, Molly Maleckar, Nickolas Forsch (supporting: Andrew McCulloch, Joakim Sundnes) — Simula Research Laboratory, Oslo University Hospital |
| **Code** | github.com/Sheng-Ya/VAE_Simula |

**Contents**

**[[#7. Applying the normative model to the disease cohort]]**

[[#7.1 Design: two channels, one model each]]

[[#7.2 The reference distribution, threshold, and excluded patients]]

[[#7.3 The main result: disease is in the motion, not the resting shape]]

[[#7.4 If the reconstruction is abnormal, which part of the heart contributes most?]]

**[[#8. Future work]]**

[[#8.1 VAE Model Improvement]]

[[#8.2 Task 6: correlation with the clinical variables]]

[[#8.3 Mismatch between the healthy reference and patient cohort]]

**[[#9. Other Plots]]**

**[[#Appendix A. Per-patient OOD scores]]**

# 7. Applying the normative model to the disease cohort

The following results are produced by scripts/ood_score.py, which reads the disease meshes and scores each patient against the two models, β = 0.01 and β = 0.1.

## 7.1 Design: two channels, one model each

The brief asks for OOD quantification in two ways, and each is served by the model trained for it.

1. **Reconstruction error:** β = 0.01 model. Loss used the Chamfer distance, and the score was the mean coverage RMS in millimetres.
2. **Latent distance:** β = 0.1 model. Score was **Mahalanobis distance** to a Gaussian fitted to healthy ED encodings, with a ridge-regularised covariance. Mahalanobis distance was used over Euclidean because the healthy latent has unequal variance and correlation across dimensions.

The model encodes the patient’s ED shape into a latent vector and uses it to predict ES. The two OOD scores assess different stages of this process. **Latent-space distance** (*z*) asks whether the patient’s ED input resembles the healthy ED shapes learned by the encoder. **Reconstruction error** compares the predicted ES with the patient’s actual ES, to compare with healthy ED-to-ES behaviour. Therefore, the latent score detects unusual **starting ED shape**, while reconstruction error detects unusual **outcome ES shape given starting ED**.

## 7.2 The reference distribution, threshold, and excluded patients

A score is only meaningful relative to healthy variation. We therefore score 1,024 held-out synthetic healthy hearts using the same pipeline. A patient was classified as OOD if their score exceeds the healthy 95th percentile: 2.75 mm reconstruction error or 9.9 Mahalanobis distance.

Three patients were excluded: Patient 302 (poor biv-me mesh fit), Patient 173 (RV outflow tract outlier), and Patient 203 (Patient 202 duplicate).

The image appears to be a scatter plot or graph comparing two sets of data: one showing a distribution of local reconstruction errors (recon) in millimeters, and the other showing the relationship between normative (expected) and actual error values for a specific number (302) across different values, possibly in a study or experiment.  AI-generated content may be incorrect.

![[Figure_23.png]]

**Figure 23.** Patient 302: poor biv-me mesh fit. Predicted normative ES against actual ES

The image depicts a scatter plot comparing the actual error in local reconstruction (in millimeters) against the normative error statistics for a sample size of 173, highlighting the distribution and variance in error magnitude.

![[Figure_24.png]]

**Figure 24.** Patient 173: an anatomically large right-ventricular outflow tract with a normal LV.

## 7.3 The main result: disease is in the motion, not the resting shape

Scoring the remaining 21 available patients gave **21 of 21 flagged out of distribution on reconstruction error and 0 of 21 on latent distance**.

The reconstruction scores range from 3.06 mm (patient 215) to 6.66 mm (patient 218), with a median of 4.67 mm, against a healthy mean floor of 1.94 mm and a healthy 95th percentile of 2.75 mm. Every patient sits between the 97.1st and 99.9th healthy percentile. The latent scores range from 5.01 to 8.51 with a median of 6.30, all below the 9.9 threshold, though the whole cohort sits above the healthy median. Individual patient scores are reported in Appendix A.

**The disease signature in this cohort therefore lies in the ED-to-ES motion (reconstruction error), not in the resting ED shape (latent space distance).**

![[Figure_25.png]]

**Figure 25.** Reconstruction-error OOD. The healthy reference distribution (box) against each patient's score (strip).

![[Figure_26.png]]

**Figure 26.** Latent-space OOD. Left, the cohort projected into the healthy latent PCA plane; right, Mahalanobis distances against the healthy reference. The cohort sits slightly above the healthy median

## 7.4 If the reconstruction is abnormal, which part of the heart contributes most?

Raw errors are not directly comparable because healthy reconstruction prediction error differ by structure (median error LV: 1.58 mm, RV: 1.98 mm) so the RV tends to fit worse than the LV even in a healthy heart.

The fix is a **standardised ratio**: each patient's substructure coverage RMS divided by that substructure's healthy median error. The resulting ratios (recon_LV_x, recon_RV_x and recon_EPI_x) show how large the patient’s substructure error is relative to healthy hearts.

Across the 21 patients the dominant substructure error was the **RV in 11 patients, LV in 6 patients and epicardium in 4 patients**. Patient 218, for example, is RV-dominant (4.11; epicardium 3.44), whereas patient 232 is LV-dominant (3.61; RV 2.67). These patterns suggest distinct regional reconstruction phenotypes. The prevalence of RV-dominant errors is notable in a disease of the mitral valve, which is a left-sided structure.

Dominant RV substructure error could reflect RV mechanistic loading differences but I believe it is more likely the poorer RV mesh fitting due to the great variability in RV outflow tract segmentations between patients.

![[Figure_27.png]]

**Figure 27.** Standardised per-substructure phenotype. Each patient's coverage error divided by that substructure's healthy median substructure error.

![[Figure_28.png]]

**Figure 28.** The most extreme RV-dominant phenotype (patient 218): reconstruction 6.66 mm, RV ratio 4.11. The error heat map localises the discrepancy to the right ventricle, with the LV comparatively preserved.

![[Figure_29.png]]

**Figure 29.** An LV-dominant phenotype (patient 232): reconstruction 5.43 mm with an LV ratio of 3.61 against an RV ratio of 2.67 — the opposite pattern to Figure 28.

# 8. Future work

## 8.1 VAE Model Improvement

Refer to *Theory and Final Trained Models* section 3.4, 5.9, and 5.12

## 8.2 Task 6: correlation with the clinical variables

Clinical CSV describing MAD and MVP characteristics and arrhythmia outcomes were not linked to the scored cohort here. Everything needed on this side of the join exists: checkpoints/ood_results/ood_scores.csv holds, per patient, the reconstruction magnitude, the per-substructure errors, the standardised ratios, the dominant substructure, the latent Mahalanobis distance and both percentiles.

Further analysis:

- Join the clinical and OOD datasets by patient ID, excluding patients 203, 173, and 302.
- Apply the pipeline to the larger cohort
- Test whether recon_cover_rms is associated with arrhythmia status.
- Test the LV, RV, and epicardial reconstruction ratios separately to assess regional phenotypes.
- Compare the VAE scores with the predecessor project’s PCA modes in the same patients.

## 8.3 Mismatch between the healthy reference and patient cohort

The model was trained and calibrated on **synthetic atlas hearts** , but evaluated on **real patient meshes fitted with biv-me**. The synthetic shapes, generated from a linear PCA atlas, are smoother than real meshes, which contain fitting residuals, segmentation noise, and acquisition artefacts. The observed separation may therefore reflect differences between the two populations rather than mitral valve disease.

The necessary control is a population of **real healthy cases fitted with biv-me**. Comparing synthetic and real healthy hearts would quantify the population mismatch, and comparing this with diseased patients would better isolate disease-associated difference.

# 9. Other Plots

![[Figure_30.png]]

**Figure 30.** Latent traversal of the β = 0.1 model: each row walks one latent dimension across ± 3 SD with all others held at the mean. Generated by scripts/plot_latent_traversal_beetz.py.

![[Figure_31.png]]

**Figure 31.** Just comparing a healthy atlas heart and a diseased heart (patient 204). Generated by scripts/plot_healthy_vs_diseased_recon.py.

# Appendix A. Per-patient OOD scores

The 21-patient working cohort, from checkpoints/ood_results/ood_scores.csv. Reconstruction values are coverage RMS in millimetres against the predicted normative ES; the _x columns are the standardised ratios of Section 7.4 (error divided by that substructure's healthy floor). Healthy 95th-percentile thresholds: reconstruction 2.75 mm, latent Mahalanobis 9.9. Excluded: 302 (mesh fit), 173 (RVOT outlier), 203 (duplicate of 202).

| **Patient** | **Recon (mm)** | **LV x** | **RV x** | **EPI x** | **Dominant** | **Recon pctile** | **Latent** | **Latent pctile** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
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
