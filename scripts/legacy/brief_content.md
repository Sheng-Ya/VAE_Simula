# Project Handover Brief

SUBTITLE: Biventricular point-cloud VAE — UK Biobank normals versus the Oslo MAD/MVP cohort
META: Project | SSCP 2026, "Analyzing motion signatures in valvular heart disease using biventricular shape modelling" — [author name], September 2026
META: Companion documents | Results summary (8 pages); full handover (decisions, theory, literature, script-by-script repository guide)

COMPACT
HEADER

**What it is.** A variational point-cloud autoencoder trained only on healthy UK Biobank atlas hearts to learn normal end-diastole to end-systole (ED to ES) contraction, then applied to the Oslo mitral annular disjunction and mitral valve prolapse cohort as a normative benchmark. For each patient it predicts the ES a healthy heart of that ED geometry would have reached: the discrepancy against the actual ES measures abnormal **motion**, and encoding the ED cloud measures abnormal **resting shape**. Five of the brief's six tasks are complete.

**Headline result.** On the 21-patient working cohort, **21 of 21 are out of distribution on motion and 0 of 21 on resting shape** — the signature is in the contraction, not the resting anatomy. Reconstruction error spans 3.06 to 6.66 mm (median 4.67) against a healthy floor of 1.94 mm and a 95th-percentile threshold of 2.75 mm; latent Mahalanobis distances span 5.01 to 8.51 against a threshold of 9.9. The latent null is not an artefact: all 32 latent dimensions are active, and Mahalanobis distance is affine-invariant, so no KL weight could change it.

**Secondary result.** Dividing each patient's per-substructure error by that structure's healthy floor (LV 1.58, RV 1.98, EPI 2.22 mm) gives a standardised phenotype score: the cohort splits RV-dominant in 11 patients, LV-dominant in 6, epicardium-dominant in 4 — unexplained for a left-sided lesion, and the most promising untested biomarker here.

**The models.** Two, identical except for the KL weight, because the two OOD channels want different things from the latent. Both are 3-label (free wall merged into the RV to match the disease meshes), 300 epochs. Recomputed as Beetz et al. (2025) report theirs, this is 1.75 mm mean Chamfer — sub-voxel, at parity with the method reproduced.

TABLE:
| Checkpoint | beta | Coverage / precision | Serves |
| `2026-07-22_1147_chamfer_crisp_3label` | 0.01 | 1.94 / 1.99 mm | Reconstruction-error OOD |
| `2026-07-22_1149_chamfer_crisp_3label_b1` | 0.1 | 2.05 / 2.13 mm | Latent-space OOD |

**Not done.** Task 6, the clinical correlation: the scores sit in `checkpoints/ood_results/ood_scores.csv`, but the MAD/MVP spreadsheet was never joined. The domain-shift control is outstanding — the healthy reference is *synthetic* atlas data while patients are real biv-me meshes, so part of the OOD signal is that difference rather than disease. The within-cohort ranking, phenotype split and latent null are robust to this; an absolute claim is not. A latent sweep at 48 and 64 dimensions was trained but never judged on OOD separation, the correct criterion.

**Before running anything.** No dataset or checkpoint is in git: the atlas (`data/UKBRVLV.h5`) and disease meshes (`datasets/VTK_MVD/`) must be copied in, and the trained models live on the lab machine and cost about a GPU-day each to regenerate, so copy them to durable storage first. The meshes sit 3 to 20 degrees rotated from the canonical atlas frame and the encoder has no rotation tolerance, so the rigid ICP in `datasets/align.py` must stay enabled or tilted healthy hearts score as diseased. `VAE_EXPERIMENT` selects the training configuration and its default is *not* the production model. Evaluate with `scripts/analyze_crisp_run.py` and `plot_crisp_run.py`; older scripts assume a tensor-output decoder and fail on these models.

**Where things are.** `scripts/ood_score.py` is the whole of Tasks 4 and 5 and self-validates with `--self-test` (no patient data needed); `datasets/mvd_dataset.py` is the disease loader; `train.py`'s `main()` registers every configuration ever run. `scripts/` holds 26 live tools — about eight of which you would use in practice — with 14 superseded ones kept in `scripts/legacy/` as the experiment record.

**Next steps, in order.** (1) The domain-shift control — no new code, decisive for the headline claim. (2) Task 6 against the existing scores, testing per-substructure ratios as well as the headline magnitude, and comparing with the predecessor project's PCA modes. (3) Re-score with the z48 and z64 checkpoints. (4) A correspondence-based per-point loss — both datasets have point correspondence, and the comparable papers whose data has it train with MSE rather than Chamfer; the largest remaining accuracy lever, needing a decoder rewrite. Also outstanding: the repository has no licence file, and it is a fork of `ComputationalPhysiology/ukb-shape-vae` (baseline `0f10056`, production code `c73f6e6`).
