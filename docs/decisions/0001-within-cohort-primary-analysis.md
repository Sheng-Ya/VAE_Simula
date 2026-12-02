# 0001: The primary analysis is within the MVD cohort

Status: accepted, 2026-11-30. The supervisors are to confirm the outcome and the score.

## Context

The normative model is trained on synthetic healthy hearts from the UK Biobank atlas. It is
calibrated on a healthy control cohort of about 85 subjects. Those controls come from a different
centre than the Oslo MVD cohort, and their scanners and protocols are still being checked. Any
difference between controls and patients therefore mixes disease with site effects (scanner, field
strength, protocol, operator, biv-me fitting conditions). The earlier headline, "24/24 patients
OOD", was exactly such a comparison, and the domain shift alone could produce it.

## Decision

The primary analysis is an association **within the MVD cohort**: global ES prediction error
against the arrhythmic outcome as defined in Monopoli et al. (FIMH 2025). All subjects come from the
same site, so site effects are shared and cancel out.

- **Secondary measures:** latent distance, and ES prediction error for each region, with a
  multiple-comparison correction.
- **Role of the healthy control cohort:** it sets the scale of the scores and the latent reference.
  Comparing controls with patients (for example, "X% of patients exceed the healthy p95") is
  reported as descriptive only, with each site's scanner and protocol stated.
- **Fixed in advance:** the outcome, the score and the QC exclusion rules are all fixed before any
  subject is scored.

## Consequences

- A headline claim such as "N% of MVD hearts move abnormally" can't be made. The claim is about
  association with outcome, not about prevalence.
- The analysis needs enough patients with and without the outcome. The current Oslo cohort
  (about 21 patients after QC) is underpowered, and the planned expansion is what makes this design
  viable.
- Comparing patients with controls only becomes a valid primary analysis if same-site controls are
  obtained later, or the site effect is harmonised. That would need a new decision record to
  replace this one.
