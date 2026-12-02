# VAE_Simula

A normative model of healthy ED→ES biventricular motion, used to score how far mitral-valve-disease
hearts lie outside healthy behaviour.

## Language

### Cohorts

**Synthetic healthy heart**:
An ED/ES point-cloud pair generated from the UK Biobank atlas by drawing PCA scores in standard-deviation units.
_Avoid_: healthy sample, pseudo-patient, atlas heart

**Healthy control cohort**:
Real healthy subjects (about 85, from a different centre than the patients) whose CMR is fitted with biv-me exactly like the patients.
_Avoid_: healthy reference, real healthy, controls (unqualified)

**MVD cohort**:
The Oslo mitral-valve-disease patients (MAD and/or MVP) whose biv-me meshes are scored.
_Avoid_: diseased cohort, patients (unqualified)

### Out-of-distribution scores

**ES prediction error**:
The distance in mm between the ES shape the model predicts from a subject's ED and the subject's measured ES.
_Avoid_: recon OOD, motion OOD, motion abnormality, reconstruction error

**Latent distance**:
The Mahalanobis distance of a subject's encoded ED from the healthy control cohort's latent distribution.
_Avoid_: latent OOD, shape OOD

### Quality control

**QC exclusion**:
Removing a subject because of biv-me fit flags or residuals, under rules fixed before any VAE scoring is seen.
_Avoid_: triage, outlier removal
