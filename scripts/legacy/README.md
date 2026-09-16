# Superseded scripts

These ran during the experiments described in *Theory and Final Trained Models* and are
kept as the evidence record. They are **not** part of the delivered pipeline. Everything
needed to train, evaluate and apply the two production models lives one level up in
`scripts/`; see `Code_Structure.docx`.

Run them from the repository root with `PYTHONPATH=.`, as before.

## Reconstruction analysis and plotting (pre-budget)

`analyze_run.py`, `plot_per_substructure.py`, `plot_recon_honest.py`,
`plot_recon_beetz_style.py`, `analyze_motion_plot.py`, `analyze_density_bias.py`

These predate per-substructure point budgets: they index `dense[:, i]` and therefore fail
on both production models. Use `scripts/analyze_crisp_run.py` and
`scripts/plot_crisp_run.py` instead.

## The EMD investigation

`analyze_emd_run.py`, `plot_recon_emd.py`, `check_emd_eps.py`

Belong to a fine-tune that regressed and was reverted. `emd_loss` itself is still in
`models/loss.py`.

## One-off diagnostics

`verify_recon.py`, `es_autoencoder_sanity.py`, `compare_beetz_metric.py`

`verify_recon` and `es_autoencoder_sanity` index the decoder output as a tensor, and
`verify_recon` also hardcodes a July-2026 checkpoint path. `compare_beetz_metric` restates
a run's error the way Beetz et al. (2025) report it, for literature comparison only.

## Smoke tests

`smoke_new_config.py`, `smoke_loss_fix.py`, `smoke_emd.py`, `smoke_dwc.py`,
`smoke_chamfer_crisp_rvfw5.py`, `smoke_3label.py`, `smoke_crisp.py`

One per configuration change: a short local run that validated the change before it was
given a GPU-day on the shared machine. Each guards a configuration that no longer exists
in the experiment registry (`smoke_crisp` is four-label). `scripts/validate_vae.py` — the
inherited end-to-end loop — stays in `scripts/` because the test suite imports it.

## Inherited utilities

`plot_point_cloud.py`, `avg_nearest_neighbor_distance.py`

From the upstream repository: render an atlas point cloud, and report mean nearest-neighbour
point spacing. Nothing in the current pipeline calls them.

## Deliverable builders

`build_handover_doc.py` (+ `handover_content.md`, `summary_content.md`,
`brief_content.md`, `.docbuild_stamps.json`), `build_presentation.py`

`build_handover_doc.py` generated the original single handover document and its two short
companions from markdown. **Do not run it.** Those documents have since been split by hand
into `Theory_and_Final_Trained_Models.docx`, `Analysing the Diseased Cohort.docx` and
`Code_Structure.docx`, and edited in Word; the markdown sources here are a snapshot from
14 September 2026 and no longer match. Rebuilding overwrites the edited `.docx` in place —
it has destroyed a day of edits once. The builder now fingerprints what it writes and
refuses to overwrite a file it did not last write, but the safe rule is to edit the Word
files directly. `build_presentation.py` regenerates the July 2026 27-slide `.pptx`, which
the written documents supersede.
