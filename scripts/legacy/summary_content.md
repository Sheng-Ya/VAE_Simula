# Motion Signatures in Mitral Valve Disease: Results Summary

SUBTITLE: A biventricular point-cloud VAE trained on UK Biobank normals, applied to the Oslo MAD/MVP cohort

META: Project | SSCP 2026 — "Analyzing motion signatures in valvular heart disease using biventricular shape modelling"
META: Prepared by | [author name], September 2026
META: Code | github.com/Sheng-Ya/VAE_Simula (fork of ComputationalPhysiology/ukb-shape-vae)
META: Full detail | Every decision, the supporting theory and literature, and a script-by-script guide to the repository are in the companion handover document

HEADER

## 1. What was built, and what it shows

A variational point-cloud autoencoder was trained **only on healthy UK Biobank atlas hearts** to learn the normal end-diastole to end-systole (ED to ES) contraction. Applied to a patient it predicts the ES shape a healthy heart of that end-diastolic geometry would have reached, so the discrepancy against the ES the patient actually reached is a measure of abnormal motion. The model was then applied to the Oslo mitral annular disjunction (MAD) and mitral valve prolapse (MVP) cohort and scored two ways, as the brief specifies: by reconstruction error and by latent-space deviation.

```
UKBB atlas  ->  synthetic healthy ED/ES pairs  ->  train PointVAE (ED in, predict ES)
                                                          |
Oslo CMR -> biv-me meshes -> ED/ES + rigid ICP  ---------->+--> predicted normative ES
                                                          |     vs actual ES  = motion OOD
                                                          +--> encode ED      = shape OOD
```

**The headline result is a dissociation.** Every patient in the working cohort is out of distribution on motion; none is out of distribution on resting end-diastolic shape. The disease signature in this cohort is in how the heart contracts, not in what it looks like at rest — which is the premise the project was built to test.

Five of the brief's six tasks are complete. Task 6, the correlation with clinical MAD/MVP and arrhythmia variables, was not started because the clinical spreadsheet was never joined to the scored cohort; the scores are computed and waiting.

## 2. The healthy normative model

Two models were trained, identical except for the weight on the KL term (beta), because the two OOD channels want different things from the latent space: the reconstruction channel wants the lowest possible healthy error floor, and the latent channel wants a regularised space in which distances are meaningful.

TABLE:
| Model | beta | Coverage | Precision | Validation KL | Serves |
| `chamfer_crisp_3label` | 0.01 | **1.94 mm** | 1.99 mm | 151 nats | Reconstruction-error OOD |
| `chamfer_crisp_3label_b1` | 0.1 | 2.05 mm | 2.13 mm | 87 nats | Latent-space OOD |

Coverage is the RMS distance from each true point to the nearest predicted point; precision is the reverse. Both are measured on held-out synthetic hearts. Per substructure the beta = 0.01 model scores LV 1.58 mm, RV 1.98 mm and epicardium 2.22 mm, with predicted mean radii at 99 to 101% of the true values, so there is no systematic inflation or deflation.

**This is at parity with the published reference method.** Beetz et al. (2025), whose architecture this implements, report a symmetric *mean* Euclidean Chamfer distance over three smooth substructures. Recomputed on the same basis, this model scores **1.75 mm mean and 1.57 mm median** — sub-voxel, and comparable to their figures. The apparent gap against their published numbers was a metric mismatch (RMS versus mean, and our inclusion of the thin RV free wall), not a deficit.

FIG: checkpoints/2026-07-22_1147_chamfer_crisp_3label_plots/beetz_style.png | The production model reconstructing a held-out healthy heart: predicted ES against ground-truth ES across the three substructures (LV, RV including free wall, epicardium). Coverage 1.94 mm, precision 1.99 mm on a heart spanning roughly 100 mm per axis.

## 3. Key result 1: the motion is abnormal

Each patient's ED cloud was passed through the beta = 0.01 model and the predicted normative ES compared against the patient's actual ES. Scores are referred to a reference distribution of 1,024 held-out healthy hearts scored through the identical code path, with a fixed seed, so the threshold is reproducible. Out of distribution means beyond the healthy 95th percentile, which is 2.75 mm.

**All 21 patients in the working cohort are out of distribution** (24 of 24 before triage). Reconstruction error ranges from 3.06 mm to 6.66 mm with a median of 4.67 mm, against a healthy floor of 1.94 mm — roughly two and a half times the healthy residual. Every patient sits between the 97.1st and 99.9th healthy percentile.

Because the flag is saturated, the deliverable quantity is the **continuous magnitude and the within-cohort ranking**, not the binary classification. A normative model applied to a disease cohort is expected to flag the cohort; what is informative is how far, and where.

FIG: checkpoints/ood_results/recon_ood_cohort.png | Reconstruction-error OOD. The healthy reference distribution against each patient's score. Every patient exceeds the healthy 95th percentile of 2.75 mm; cohort median 4.67 mm.

FIG: checkpoints/ood_results/healthy_vs_diseased_recon.png | The same result without any distribution or threshold: a healthy atlas heart and one patient reconstructed by the same healthy model on the same colour scale. Top row, the ED input; bottom row, the predicted normative ES against the true ES coloured by per-point error.

## 4. Key result 2: the resting shape is not abnormal

The second channel encodes each patient's ED cloud with the beta = 0.1 model and measures the Mahalanobis distance to a Gaussian fitted to healthy ED encodings — the direct analogue of a PCA-mode deviation score, and the method the predecessor project used. The encoder only ever sees ED, so this channel measures **resting shape**, whereas the reconstruction channel measures **motion**.

**No patient in the working cohort crosses the latent threshold** (one did before triage, and that case was excluded as a mesh-fitting failure). Distances range from 5.01 to 8.51 with a median of 6.30, against a threshold of 9.9. The cohort sits consistently above the healthy median — a mild upward shift — but never reaches significance.

Two checks make this negative result credible rather than merely absent.

**The latent is not collapsed.** Using the active-units criterion of Beetz et al. (2022), after Burda et al. (2016), both production models use **all 32 latent dimensions**, with participation ratios of 24.8 and 25.6 and an effective dimensionality of 25 to 26. This is the opposite of Beetz's own result, where 5 of 16 dimensions had collapsed onto the prior. The metric validates independently: its per-dimension KL values sum to 151.1 and 87.6 nats, matching the 151 and 87 logged during training. There is therefore no degenerate latent to blame for the null.

**The result cannot be rescued by retuning.** Mahalanobis distance is affine-invariant, and beta's dominant effect on the latent is a rescaling, so raising beta cannot push diseased hearts further from healthy ones — the scaling cancels. A planned beta sweep was cancelled on this reasoning.

A latent-dimension sweep at 48 and 64 dimensions was also trained. All dimensions are active at every width, but total KL is unchanged at 87.5 to 92.0 nats, so the extra dimensions redistribute the same information rather than encoding more: **the latent is not information-limited at 32**, and 32 should be retained.

FIG: checkpoints/ood_results/latent_ood_cohort.png | Latent-space OOD. Left, the cohort projected into the healthy latent PCA plane; right, Mahalanobis distances against the healthy reference. The cohort sits slightly above the healthy median, but no patient crosses the threshold — the resting ED shape is close to normal.

FIG: checkpoints/latent_activity/latent_activity_beetz_style.png | Per-dimension latent activity for both production models. All 32 dimensions are active and the spectrum is nearly flat, so the latent null result above is a statement about anatomy rather than an artefact of a collapsed latent.

## 5. Key result 3: two motion phenotypes

Per-substructure errors cannot be compared directly, because the healthy floors differ (LV 1.58, RV 1.98, EPI 2.22 mm). Dividing each patient's per-substructure error by the corresponding healthy floor gives a standardised ratio in which a value of 2.0 means twice the healthy residual for that structure, and the three become comparable.

The cohort splits: the dominant substructure is the **RV in 11 patients, the LV in 6 and the epicardium in 4**. The extremes are well separated — patient 218 reaches an RV ratio of 4.11 against an LV ratio of 3.03, while patient 232 reaches an LV ratio of 3.61 against an RV ratio of 2.67. These are two different motion phenotypes, and the existence of an RV-dominant group in a left-sided valve disease is the most interesting unexplained observation in the dataset. Whether it reflects genuine right-ventricular involvement, altered loading, or a fitting-quality gradient in the RV meshes is a question for the clinical variables.

This standardised score is the most promising untested biomarker the project produced: per-substructure, normalised, continuous, and it separates the cohort in a way the single headline number does not.

FIG: checkpoints/ood_results/recon_substructure_standardized.png | Standardised per-substructure phenotype: each patient's coverage error divided by that substructure's healthy floor. RV-dominant in 11 patients, LV-dominant in 6, epicardium-dominant in 4.

## 6. Validation, and why the configuration looks the way it does

**Pipeline calibration.** Before any patient data was scored, healthy held-out hearts were fed through as pseudo-patients. They land in distribution at approximately the expected 5% false-positive rate, confirming the thresholds are calibrated and that nothing in the scoring path introduces an offset.

**Cohort triage.** Three of the 24 cases were excluded after per-patient review: **302** (poor biv-me mesh fit — uniform inflation and a 25-degree tilt, extreme on both channels simultaneously), **173** (an anatomically large RV outflow tract with a normal LV, in the region the model reconstructs worst even on healthy data) and **203** (an exact duplicate of 202). The exclusions are recorded in code and can be overridden.

**Alignment is mandatory, and was validated.** The atlas is canonical, with a sample-to-sample rotation spread of about 0.5 degrees, so the encoder has no rotation tolerance; the biv-me meshes sit in scanner coordinates rotated 3 to 20 degrees away. Unaligned, a tilted but healthy heart would be flagged as diseased. Each patient is rigidly aligned onto the atlas mean by label-aware ICP, with the rotation estimated from ED and applied to both phases about a shared centroid so that the ED-to-ES motion is preserved. A synthetic 25-degree rotation is recovered as 24.99 degrees, and post-alignment residuals to the atlas fall within the healthy baseline.

The model configuration is the end point of a sequence of diagnoses, and the four that mattered are worth stating compactly.

TABLE:
| Change | Why it was made | Effect |
| Widen the latent 16 to 32 | Assumed the diffuse reconstruction was an information bottleneck | **Failed** — marginally worse; ruled out capacity and redirected the search to the loss and decoder |
| Density-aware Chamfer to plain Chamfer | The DCD temperature was mis-scaled for millimetre coordinates: beyond about 7 mm the gradient vanished, so the worst region got no signal. No temperature fixes both far-point pull and surface adherence, because the loss is bounded | Coverage 6.84 to **2.62 mm**; radial deflation from 60% to 85–94% spread. The largest single improvement, from removing a hyper-parameter |
| Per-substructure point budgets | The decoder emitted a fixed 2,048 points per structure regardless of ground truth, over-generating 26-fold on the thin free wall; surplus points spray off the surface | Precision improved about 33% — this is what the visible "fuzz" was |
| Merge the RV free wall into the RV | The disease meshes embed the free wall in the RV, so a 4-label model cannot be applied to 3-label data | Forced a re-train; also removed the worst-reconstructed structure, improving the headline to 1.94 mm |

Two further experiments were run and **not adopted**: an EMD fine-tune, which regressed to 3.85 mm because optimal transport between clouds whose point counts differ by up to 26-fold smears rather than matches; and density-weighted Chamfer on the corrected decoder, which over-expanded the RV to 106% spread. Both are recorded so they are not repeated.

## 7. Caveats

**The healthy reference is synthetic.** This is the most important qualification. The reference distribution is built from atlas back-projections, while the patients are real biv-me meshes carrying real fitting residuals and segmentation noise. Some unquantified fraction of "21 of 21 out of distribution" is that difference rather than disease. The control — pushing real healthy biv-me cases through the identical pipeline — needs no new code, only data.

Three findings are robust regardless of how that control turns out: the **within-cohort ranking**, the **per-substructure phenotypes**, and the **latent null result**, since domain shift would push the latent channel toward more detections, not fewer.

**Other limitations.** The synthetic training data has a linear ED-to-ES map, since both phases derive from the same PCA scores, so the model's non-linear capacity is unexercised during training; an ES-to-ES control confirmed that reconstruction quality is limited by the decoder, not by prediction difficulty. The cohort is 21 patients. Reconstruction sits at a ceiling of about 2 mm for this loss family, with the residual concentrated on thin structures such as the RV outflow tract. ES is defined automatically as the minimum-LV-volume frame on open surfaces, verified per patient. Alignment is rigid, and normalisation by patient height — which the supervisors use for this cohort — was not applied.

## 8. What should happen next

- **Run the domain-shift control.** No new code, decisive for the absolute claim, blocked only on obtaining real healthy biv-me cases.
- **Complete Task 6.** The per-patient scores, per-substructure ratios and phenotype labels are in `checkpoints/ood_results/ood_scores.csv` and need joining to the clinical spreadsheet. Test the per-substructure ratios as well as the headline magnitude, and compare against the predecessor project's PCA modes on the same patients. At 21 patients, report effect sizes rather than threshold-crossing p-values.
- **Settle the latent-dimension question.** Re-score with the 48 and 64-dimension checkpoints and compare healthy-versus-disease separation, which is the correct criterion — a bigger latent that also reconstructs diseased ES well would shrink the very gap being measured. Half a day.
- **Implement a correspondence-based loss.** Both datasets have point correspondence, and the two comparable papers whose data has it train with a per-point mean-squared error rather than Chamfer. This is the largest remaining accuracy lever; it requires a decoder rewrite and confirmation that atlas and biv-me point indices correspond.
- **Use the full cardiac cycle.** The disease meshes hold 25 to 39 frames and only two are used.

> The two production checkpoints are not in version control and cannot be regenerated without roughly a GPU-day each. Copying them into durable storage should precede any other work.
