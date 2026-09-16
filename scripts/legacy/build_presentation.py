"""Build the SSCP 2026 project presentation (.pptx) telling the full story:
architecture -> every training run (change + justification + reconstruction plot) ->
applying the model to the MVD disease cohort (reconstruction OOD + latent OOD).

Audience: a cardiac modeller new to this project. Numbers are grounded in the saved
checkpoint configs and the analysis in checkpoints/ (and memory current-status).

    .venv\\Scripts\\python.exe scripts\\build_presentation.py
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent.parent
CK = ROOT / "checkpoints"
OUT = ROOT / "SSCP_PointVAE_MVD_presentation.pptx"

# palette
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
TERRA = RGBColor(0xC0, 0x50, 0x2E)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
GRAY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x22, 0x22, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xEF, 0xF2, 0xF6)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
PW, PH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


# ---------------------------------------------------------------- primitives
def rect(slide, left, top, w, h, color, line=None):
    sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, w, h)
    sp.fill.solid()
    sp.fill.fore_color.rgb = color
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
    sp.shadow.inherit = False
    return sp


def text(slide, left, top, w, h, lines, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    """lines: list of (str, style_dict). style keys: size, bold, italic, color,
    level, space (Pt after), align."""
    tb = slide.shapes.add_textbox(left, top, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, item in enumerate(lines):
        s, st = item if isinstance(item, tuple) else (item, {})
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = s
        p.level = st.get("level", 0)
        p.alignment = st.get("align", align)
        if st.get("space") is not None:
            p.space_after = Pt(st["space"])
        else:
            p.space_after = Pt(4)
        r = p.runs[0] if p.runs else p.add_run()
        r.font.size = Pt(st.get("size", 16))
        r.font.bold = st.get("bold", False)
        r.font.italic = st.get("italic", False)
        r.font.color.rgb = st.get("color", DARK)
    return tb


def place_image(slide, path, left, top, box_w, box_h):
    path = str(path)
    pic = slide.shapes.add_picture(path, left, top, width=box_w)
    if pic.height > box_h:
        scale = box_h / pic.height
        pic.width = int(pic.width * scale)
        pic.height = int(box_h)
    pic.left = int(left + (box_w - pic.width) / 2)
    pic.top = int(top + (box_h - pic.height) / 2)
    return pic


def images_row(slide, paths, top, bottom, left=Inches(0.35), right=None, gap=Inches(0.2)):
    right = right if right is not None else PW - Inches(0.35)
    band_w, n = right - left, len(paths)
    cell = int((band_w - gap * (n - 1)) / n)
    for i, p in enumerate(paths):
        place_image(slide, p, int(left + i * (cell + gap)), top, cell, bottom - top)


def bullets(items):
    """Turn plain strings / (str, dict) into styled paragraphs with bullet glyphs."""
    out = []
    for it in items:
        s, st = it if isinstance(it, tuple) else (it, {})
        lvl = st.get("level", 0)
        glyph = "" if st.get("nobullet") else ("– " if lvl else "• ")
        st = {k: v for k, v in st.items() if k != "nobullet"}
        out.append((glyph + s, {"size": 14, "space": 5, **st}))
    return out


def slide(title, banner=None, body=None, body2=None, images=None, caption=None,
          notes=None, bar=NAVY):
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, PW, Inches(0.95), bar)
    text(s, Inches(0.35), Inches(0.05), PW - Inches(0.7), Inches(0.85),
         [(title, {"size": 26, "bold": True, "color": WHITE})], anchor=MSO_ANCHOR.MIDDLE)
    y = Inches(1.12)
    if banner:
        rect(s, 0, y, PW, Inches(0.5), TERRA)
        text(s, Inches(0.35), y, PW - Inches(0.7), Inches(0.5),
             [(banner, {"size": 16, "bold": True, "color": WHITE})],
             anchor=MSO_ANCHOR.MIDDLE)
        y = y + Inches(0.62)
    if body or body2:
        bh = Inches(2.45) if images else (PH - y - Inches(0.3))
        if body:
            bw = Inches(12.5) if not body2 else Inches(6.15)
            text(s, Inches(0.45), y, bw, bh, bullets(body))
        if body2:
            text(s, Inches(6.9), y, Inches(6.0), bh, bullets(body2))
        img_top = y + bh + Inches(0.08) if images else None
    else:
        img_top = y
    if images:
        images_row(s, images, img_top, PH - (Inches(0.55) if caption else Inches(0.2)))
    if caption:
        text(s, Inches(0.4), PH - Inches(0.5), PW - Inches(0.8), Inches(0.4),
             [(caption, {"size": 11, "italic": True, "color": GRAY,
                         "align": PP_ALIGN.CENTER})])
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def title_slide(title, subtitle, meta):
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, PW, PH, NAVY)
    rect(s, 0, Inches(2.5), PW, Inches(0.06), TERRA)
    text(s, Inches(0.8), Inches(1.1), PW - Inches(1.6), Inches(1.4),
         [(title, {"size": 40, "bold": True, "color": WHITE})], anchor=MSO_ANCHOR.BOTTOM)
    text(s, Inches(0.8), Inches(2.7), PW - Inches(1.6), Inches(1.6),
         [(subtitle, {"size": 22, "color": LIGHT})])
    text(s, Inches(0.8), Inches(6.2), PW - Inches(1.6), Inches(1.0),
         [(meta, {"size": 14, "color": LIGHT})])
    return s


def section(title, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, PW, PH, NAVY)
    rect(s, Inches(0.8), Inches(3.1), Inches(2.2), Inches(0.06), TERRA)
    text(s, Inches(0.8), Inches(3.2), PW - Inches(1.6), Inches(1.2),
         [(title, {"size": 34, "bold": True, "color": WHITE})])
    if subtitle:
        text(s, Inches(0.8), Inches(4.3), PW - Inches(1.6), Inches(1.0),
             [(subtitle, {"size": 18, "color": LIGHT})])
    return s


def img(*parts):
    return CK.joinpath(*parts)


# ================================================================= SLIDES
title_slide(
    "Motion signatures in valvular heart disease via biventricular shape modelling",
    "A point-cloud variational autoencoder that learns normal ED→ES motion from the "
    "UK Biobank atlas and flags mitral-valve-disease hearts as out-of-distribution",
    "SSCP 2026 project · Simula Research Laboratory / ProCardio Centre, Oslo University "
    "Hospital\nAdvisors: G. Monopoli, M. Maleckar, N. Forsch  ·  supporting A. McCulloch, "
    "J. Sundnes",
)

# ---- framing ----------------------------------------------------------------
slide(
    "The clinical problem",
    banner="Who is at risk of arrhythmia in mitral valve disease?",
    body=[
        ("Mitral annular disjunction (MAD) and mitral valve prolapse (MVP) are common, "
         "but only SOME patients develop life-threatening ventricular arrhythmia.", {}),
        ("Risk stratification is hard: the resting shape often looks near-normal — the "
         "abnormality is in how the ventricles MOVE (end-diastole → end-systole).", {}),
        ("A prior study (Monopoli et al., FIMH 2025) linked an end-systolic LV shape "
         "mode to arrhythmia using linear PCA on the same Oslo cohort.", {}),
        ("Goal here: replace linear PCA with a non-linear model of the ED→ES MOTION and "
         "use it to quantify how abnormal each patient's motion is.", {"bold": True}),
    ],
    notes="Set up the clinical stakes for a cardiac modeller. MAD/MVP = mitral valve "
          "disease. The key idea: disease is a MOTION abnormality, not just a static "
          "shape. We extend a PCA predecessor project with a non-linear deep model.",
)

slide(
    "The idea: normative modelling + out-of-distribution (OOD) detection",
    banner="Learn 'normal' motion from healthy hearts; disease = deviation from it",
    body=[
        ("Train a generative model ONLY on healthy hearts, so it learns the normal "
         "ED→ES contraction and nothing about disease.", {}),
        ("Feed it a patient's end-diastole (ED) shape; it PREDICTS the end-systole (ES) "
         "a healthy heart would reach.", {}),
        ("Two OOD scores measure abnormality:", {"bold": True}),
        ("Reconstruction-error OOD — how far the predicted 'normal' ES is from the "
         "patient's ACTUAL ES (abnormal motion).", {"level": 1}),
        ("Latent-space OOD — how far the patient's encoded shape sits from the healthy "
         "distribution in the model's latent space (abnormal shape).", {"level": 1}),
        ("Analogy: a normative growth chart — we flag hearts that fall outside the "
         "healthy band.", {"italic": True}),
    ],
    notes="This is the conceptual core. We never train on disease. The healthy model is "
          "a reference; deviation from it is the biomarker. Two complementary channels: "
          "motion (reconstruction) and shape (latent).",
)

slide(
    "Healthy training data: the UK Biobank biventricular atlas",
    body=[
        ("Source: UKBB biventricular statistical shape atlas (Mauger et al. 2019) — a "
         "PCA model (mean + 200 modes) of ED & ES shapes from thousands of subjects.", {}),
        ("We SAMPLE synthetic healthy hearts from the atlas: draw PCA scores ~ N(0, σ²) "
         "→ reconstruct a coupled (ED, ES) pair. Unlimited, correspondence-guaranteed.", {}),
        ("Each heart = a point cloud tensor (4, N≈5660): x, y, z + a region label "
         "{LV, RV, RV-free-wall, EPI}.", {}),
        ("ED and ES come from the SAME score vector, so they are one morphological "
         "sample — ED is the input, ES is the target.", {}),
    ],
    body2=[
        ("Caveat (raised for supervisors):", {"bold": True, "color": TERRA}),
        ("in the atlas, ES is an EXACTLY LINEAR function of ED (both from the same PCA "
         "scores).", {"level": 1}),
        ("So a linear model reconstructs healthy hearts almost perfectly; the VAE's "
         "non-linearity is justified by real-data deployment + being the reference "
         "method, not by the synthetic data.", {"level": 1}),
    ],
    notes="Explain why synthetic data is legitimate: the atlas IS compressed real "
          "patient data. The linearity caveat is important and honest.",
)

slide(
    "The model: a point-cloud VAE (PointVAE)",
    banner="PointNet encoder → 32-D latent → FoldingNet decoder  ·  ED in → predict ES",
    body=[
        ("Encoder (PointNet): permutation-invariant, maps the (4, N) ED cloud to a "
         "latent Gaussian (μ, logσ²).", {}),
        ("Decoder (FoldingNet): folds a 2-D grid into the 3-D ES surface, per region.", {}),
        ("Trained with a Chamfer-family reconstruction loss + a KL term (β-VAE).", {}),
        ("Design choice: ED in → predict ES (NOT autoencode both). So the reconstruction "
         "error measures abnormal MOTION, not just a static shape mismatch.", {"bold": True}),
        ("Architecture mirrors Beetz et al. 2025, the point-VAE cardiac paper this "
         "project builds on.", {"italic": True}),
    ],
    notes="Keep architecture intuitive. PointNet = order-independent encoder. FoldingNet "
          "= grid-folding decoder. The 'predict ES from ED' framing is the crux that "
          "turns reconstruction error into a motion-abnormality score.",
)

# ---- training story ---------------------------------------------------------
section("Part 1 — Building the healthy model",
        "Each run: the change made, why, and the reconstruction it produced")

slide(
    "Run 1 — the first working model (baseline)",
    banner="Config: DCD loss · latent 16 · m=256 · α=0.10 · 100 epochs · batch 16",
    body=[
        ("First end-to-end run. Loss = density-aware Chamfer (DCD); latent dim 16; "
         "decoder emits 256×16 ≈ 4096 points per region.", {}),
        ("Result: it LEARNED motion — reconstruction 11.23 beats both sanity baselines "
         "(no-motion ED=ES 13.77; static template 14.12).", {"color": GREEN}),
        ("But the reconstruction is DIFFUSE / under-fit — captures gross shape, not the "
         "surface (mean coverage ≈ 7.2 mm on a ~100 mm heart).", {"color": TERRA}),
        ("Why: 16-D bottleneck is tight, DCD tolerates a 'fog' of points, and the decoder "
         "over-generates ~5–50× too many points per region.", {}),
    ],
    images=[img("2026-07-16_2028", "full_reconstruction.png")],
    caption="Run 1 reconstruction — real ED/ES vs prediction. Correct gross shape, but a diffuse cloud, not a crisp surface.",
    notes="This is the detailed anchor slide. Establish the metric (mm coverage) and the "
          "problem (diffuse). Baselines prove it learned real motion, not a trick.",
)

slide(
    "Run 2 — widen the bottleneck (latent 16 → 32)",
    banner="Change: latent_dim 16→32 (+ faster α-warmup, early stopping, batch 64)",
    body=[
        ("Hypothesis: the blur is a capacity limit — give the model a bigger latent "
         "space to store detail.", {}),
        ("Result: NO improvement — marginally worse (coverage 7.2 → 8.8 mm); the loss "
         "plateaus by epoch ~21 and never recovers.", {"color": TERRA}),
        ("Conclusion: reconstruction fidelity is NOT limited by latent capacity. Stop "
         "tuning latent_dim / epochs and find the real bottleneck.", {"bold": True}),
    ],
    images=[img("2026-07-20_1509", "analysis_reconstruction.png")],
    caption="Run 2 — more latent capacity did not sharpen the reconstruction. A negative result that redirected the whole effort.",
    notes="Important scientific moment: a clean negative result rules out the obvious "
          "knob (capacity) and forces a proper diagnosis (next slide).",
)

slide(
    "Diagnosis — why it was blurry (two root causes)",
    body=[
        ("Root cause 1 — the loss was mis-scaled for millimetre coordinates.", {"bold": True}),
        ("DCD with α=0.10 saturates beyond ~7 mm: exp(-α·d²) ≈ 0, so any point far off "
         "(e.g. the RV, ~15 mm off) gets ZERO gradient → it can never be pulled in.", {"level": 1}),
        ("Root cause 2 — the decoder over-generates points.", {"bold": True}),
        ("It emits a fixed ~4096 points/region regardless of the true count (RV free "
         "wall has only 78) → surplus points spray off the surface = the visible fuzz.", {"level": 1}),
        ("Fix plan: (a) un-saturate the loss, (b) match output point counts to the "
         "anatomy, (c) train the encoder harder.", {"color": GREEN}),
    ],
    notes="No image — this is the 'aha'. Two mechanistic causes, both fixable. Frames the "
          "next three runs. Emphasise: loss + decoder, not capacity.",
)

slide(
    "Run 3 — un-saturate the loss + cut over-generation",
    banner="Change: α 0.10→0.004 · m 256→128 · encoder LR 1e-4→1e-3",
    body=[
        ("Lowering α keeps the DCD gradient alive at large distances; halving m cuts the "
         "point over-generation; raising the encoder LR trains the latent properly.", {}),
        ("Result: best so far — mean coverage 8.8 → 6.8 mm, and the stuck RV unsticks "
         "(15.2 → 9.7 mm), exactly as the diagnosis predicted.", {"color": GREEN}),
        ("But a new problem appears: the heart is DEFLATED — predicted radii shrink "
         "(RV cavity to ~60% of true), a systematic under-filling.", {"color": TERRA}),
    ],
    images=[img("2026-07-20_2059", "recon_honest.png"),
            img("2026-07-20_2059", "per_substructure.png")],
    caption="Run 3 — the RV moves again, but every chamber is shrunken (spread ratios well below 100%): a deflated heart.",
    notes="Progress + a new, subtle failure the student caught: shrinkage. Note per-"
          "substructure spread ratios expose it — inspect substructures, not just the "
          "global number.",
)

slide(
    "Run 4 — fix the shrinkage: DCD → plain Chamfer",
    banner="Change: recon_loss density-aware-Chamfer → plain Chamfer",
    body=[
        ("Why deflation happens: DCD's gradient is BOUNDED, so once points sit inside "
         "the true surface it stops pushing them out. Plain Chamfer's gradient GROWS "
         "with distance → it keeps pulling the surface to full size.", {}),
        ("Result: the breakthrough run. Mean coverage 6.8 → 2.6 mm, precision → 3.4 mm, "
         "spread ratios 85–94% (deflation gone); median point error ≈ 1.5 mm.", {"color": GREEN}),
        ("Uniform ~2–3 mm error across all regions — good for a thresholding/OOD goal.", {}),
    ],
    images=[img("2026-07-21_1035", "recon_honest.png"),
            img("2026-07-21_1035", "per_substructure.png")],
    caption="Run 4 — plain Chamfer removes the shrinkage; prediction (orange) now fills the true ES surface (blue). ~2.6 mm.",
    notes="The single biggest fidelity jump. Explain the gradient argument simply: "
          "bounded vs unbounded loss. This becomes the workhorse loss.",
)

slide(
    "Engineering — an in-memory dataset cache (speed)",
    banner="Change: precompute all (ED, ES) pairs once  ·  1h43m → 16 min per run",
    body=[
        ("Bottleneck was CPU-side atlas point generation, not the GPU (the GPU sat "
         "near-idle each epoch).", {}),
        ("Cache every (ED, ES) pair once at start-up (deterministic → safe), reuse across "
         "all epochs. ~6–7× faster, verified bit-identical to the uncached run.", {"color": GREEN}),
        ("The one-time build is parallelised across CPU cores; cached epochs are then "
         "GPU-bound. This turned experiments into a ~15-minute loop.", {}),
    ],
    notes="A practical slide — shows engineering rigour and why iteration got fast. "
          "Bit-identical A/B was validated. Enables the many runs that follow.",
)

slide(
    "Runs 5–6 — two losses that did NOT win",
    banner="Tested for sparse-region coverage; kept plain Chamfer as the reference",
    body=[
        ("Run 5 — Earth Mover's Distance (EMD) fine-tune: near-bijective matching, "
         "hoped to cover thin/sparse regions. REGRESSED (2.6 → 3.9 mm): with mismatched "
         "point counts its transport plan smears. Reverted.", {"color": TERRA}),
        ("Run 6 — density-weighted Chamfer: up-weight sparse points (RV free wall, "
         "outflow tube). A marginal, strict improvement (2.59 mm) but small.", {}),
        ("Takeaway: within the Chamfer loss family we were near a ceiling (~2.1–2.6 mm). "
         "The binding constraint was now the DECODER, not the loss.", {"bold": True}),
    ],
    images=[img("2026-07-21_1359_end_finetune",
                "2026-07-21_1359_emd_finetune_recon_honest.png"),
            img("2026-07-21_1720_dwc_finetune",
                "2026-07-21_1720_dwc_finetune_beetz_style.png")],
    caption="Left: EMD blurs the surface (reverted). Right: density-weighted Chamfer — a small, honest gain.",
    notes="Show that alternatives were tried and rejected on evidence. Motivates the "
          "decoder-focused 'crisp' run. A sanity test (ES→ES) also showed the diffuseness "
          "is decoder capacity, not prediction difficulty.",
)

slide(
    "Run 7 — the 'crisp' model: three decoder/training levers at once",
    banner="Per-region point budgets  +  coordinate normalisation  +  long training",
    body=[
        ("1. Per-region point budgets — decoder emits ≈ the true count per region "
         "(e.g. RV free wall 128 not 2048) → kills the off-surface spray.", {}),
        ("2. Coordinate normalisation — encode/decode in a unit box (FoldingNet folds a "
         "unit grid far better than a ±100 mm heart); loss stays in mm.", {}),
        ("3. Long training — 16 384 samples × 400 epochs (~92k steps, ~14× before).", {}),
        ("Result: NEW BEST — mean coverage 2.12 mm, precision 2.23 mm (precision improved "
         "~33%). On Beetz's own metric (mean Chamfer, his 3 regions) = 1.75 mm ≈ PARITY "
         "with the published model.", {"color": GREEN, "bold": True}),
    ],
    images=[img("2026-07-21_1956_chamfer_crisp_plots", "beetz_style.png")],
    caption="Run 7 — ED (input) · ES (truth) · ES (prediction) · overlay. A crisp, correctly-sized surface. ≈ Beetz parity.",
    notes="The headline healthy result. Explain each lever in one line. The Beetz-metric "
          "reframe matters: we are not behind the literature; the earlier gap was RMS-vs-"
          "mean + including the hard free wall.",
)

slide(
    "Run 8 — testing the ceiling (density-weighted crisp)",
    banner="Change: density-weighted Chamfer on the crisp decoder + smaller RVFW budget",
    body=[
        ("Tried to squeeze the last bit with the density-weighted loss on the crisp "
         "decoder.", {}),
        ("Result: slightly WORSE (2.22 / 2.26 mm) — it over-expanded the RV. Not adopted.", {"color": TERRA}),
        ("Conclusion: the no-rewrite / Chamfer-family regime is CLOSED at ~2.1 mm. The "
         "only remaining lever is a correspondence-based per-point loss — which needs a "
         "decoder rewrite (deferred).", {"bold": True}),
    ],
    images=[img("2026-07-22_0119_dwc_crisp_plots", "beetz_style.png")],
    caption="Run 8 — a controlled negative: confirms Run 7 sits at the practical ceiling for this loss family.",
    notes="Shows we probed the ceiling deliberately. Sets up the honest statement that "
          "further gains need a bigger change (correspondence loss + decoder rewrite), "
          "which was scoped but deferred.",
)

slide(
    "Run 9 — the production model: 3 labels to match the disease data",
    banner="Change: merge RV free wall into RV (4→3 labels)  ·  two β values",
    body=[
        ("The disease meshes embed the RV free wall inside the RV → 3 labels {LV, RV, "
         "EPI}. The healthy model must match, so we merge the free wall into RV.", {}),
        ("Two versions, one per OOD channel:", {"bold": True}),
        ("β = 0.01 (recon model): crispest reconstruction, mean coverage 1.94 mm — used "
         "for reconstruction-error OOD.", {"level": 1, "color": GREEN}),
        ("β = 0.10 (latent model): more regularised, prior-matched latent (KL 151→87) — "
         "used for latent-space OOD.", {"level": 1, "color": GREEN}),
        ("Merging the hardest region (free wall) into RV also dropped the headline error "
         "below the 4-label model.", {}),
    ],
    images=[img("2026-07-22_1147_chamfer_crisp_3label_plots", "beetz_style.png"),
            img("2026-07-22_1147_chamfer_crisp_3label_plots", "recon_honest.png")],
    caption="Run 9 (β=0.01) — the final healthy model. 1.94 mm mean coverage; median point error 1.3 mm (sub-voxel).",
    notes="Explain why two models: the two OOD channels want different things (sharp "
          "reconstruction vs well-structured latent). This is the pair we deploy on "
          "disease.",
)

slide(
    "The training arc at a glance",
    body=[
        ("Mean reconstruction error (coverage RMS) across the runs:", {"bold": True}),
        ("Run 1 baseline (DCD, z16) .......... 7.2 mm", {"level": 1}),
        ("Run 2 latent 32 (failed) ........... 8.8 mm", {"level": 1, "color": TERRA}),
        ("Run 3 α-fix + m=128 ................ 6.8 mm  (but deflated)", {"level": 1}),
        ("Run 4 plain Chamfer ................ 2.6 mm  ← breakthrough", {"level": 1, "color": GREEN}),
        ("Run 6 density-weighted Chamfer ..... 2.59 mm", {"level": 1}),
        ("Run 7 crisp (budgets+norm+long) .... 2.12 mm  ← Beetz parity", {"level": 1, "color": GREEN}),
        ("Run 9 3-label, β=0.01 (final) ...... 1.94 mm  (median 1.3 mm)", {"level": 1, "color": GREEN, "bold": True}),
        ("Every gain came from the LOSS and DECODER, never from latent size or epochs "
         "alone.", {"italic": True}),
    ],
    notes="The one-slide summary of Part 1. Drive home the narrative: diagnosis-led "
          "improvements, not brute force. ~3.7× error reduction end to end.",
)

# ---- disease application -----------------------------------------------------
section("Part 2 — Applying the model to mitral valve disease",
        "Reconstruction OOD and latent-space OOD on the Oslo MAD/MVP cohort")

slide(
    "The disease cohort and how we ingest it",
    body=[
        ("Oslo MAD/MVP cohort: 24 patients, biventricular surface meshes (biv-me fits of "
         "CMR), one mesh per cardiac frame.", {}),
        ("Per patient we build the same (4, N) ED/ES clouds as the atlas:", {"bold": True}),
        ("ED = frame 0; ES = frame of minimum LV cavity volume.", {"level": 1}),
        ("Rigid ICP alignment into the atlas orientation (the atlas is canonical; the "
         "scans are tilted 3–25°).", {"level": 1}),
        ("Down-sample to the atlas point counts for a like-for-like comparison.", {"level": 1}),
        ("The disease data is NEVER used for training — only scored against the healthy "
         "model.", {"italic": True}),
    ],
    notes="Explain the data engineering that makes disease clouds comparable to the "
          "healthy training clouds: frame picking, rigid alignment, resampling. Stress "
          "no training leakage.",
)

slide(
    "How the two OOD scores are computed",
    body=[
        ("Reconstruction-error OOD (β=0.01 model):", {"bold": True}),
        ("patient ED → predicted normative ES → per-region Chamfer distance to the "
         "ACTUAL ES. Large = abnormal motion.", {"level": 1}),
        ("Latent-space OOD (β=0.10 model):", {"bold": True}),
        ("encode patient ED → Mahalanobis distance to the healthy latent Gaussian "
         "(fitted on held-out healthy encodings). Large = abnormal shape.", {"level": 1}),
    ],
    body2=[
        ("Reference & threshold:", {"bold": True}),
        ("both scores are compared to a HEALTHY held-out distribution; a patient is "
         "'OOD' beyond the healthy 95th percentile.", {"level": 1}),
        ("Validated on healthy pseudo-patients: they score in-distribution, with the "
         "~5% false-positive rate expected at p95.", {"level": 1, "color": GREEN}),
    ],
    notes="Define the two scores precisely and the p95 threshold. Mention the self-test "
          "calibration — healthy-as-patient behaves correctly, so the thresholds are "
          "trustworthy.",
)

slide(
    "Result — reconstruction-error OOD: every patient is abnormal",
    banner="24 / 24 patients beyond the healthy p95 (2.75 mm)",
    body=[
        ("All patients reconstruct far worse than any healthy heart — the healthy-trained "
         "model cannot reproduce their ED→ES motion.", {"color": GREEN}),
        ("The motion abnormality is a strong, consistent signal; the useful quantity is "
         "the CONTINUOUS magnitude (it ranks patients), not just the binary flag.", {}),
    ],
    images=[img("ood_results", "recon_ood_cohort.png")],
    caption="Reconstruction error per patient (red) vs the healthy held-out band (green box). Every patient is clearly separated.",
    notes="Headline disease result #1: the motion channel fires for all patients. Note "
          "the caveat is coming (domain shift) — but the separation is dramatic.",
)

slide(
    "Result — latent-space OOD: the shape looks near-normal",
    banner="Only 1 / 24 crosses p95 — the disease is in the MOTION, not the ED shape",
    body=[
        ("The patients' end-diastolic SHAPES sit inside the healthy latent distribution "
         "(whole cohort shifted up, but only one patient beyond p95).", {}),
        ("This dissociation is the key scientific finding: reconstruction (motion) "
         "separates strongly while latent (shape) barely moves.", {"bold": True}),
        ("It matches the clinical picture — MAD/MVP hearts can look near-normal at rest "
         "and reveal themselves in how they contract.", {}),
    ],
    images=[img("ood_results", "latent_ood_cohort.png")],
    caption="Latent PCA (left): patients (blue) sit within the healthy cloud. Mahalanobis distance (right): mostly below the p95 line.",
    notes="Headline disease result #2 and the punchline: motion, not static shape, is the "
          "signal. This is exactly what the 'predict ES from ED' design was meant to "
          "isolate.",
)

slide(
    "Quality control — triage before interpretation",
    banner="Three cases excluded so artefacts don't masquerade as disease",
    body=[
        ("302 — poor biv-me mesh fit: extreme on BOTH channels with uniform inflation + "
         "a 25° tilt → a pose/fitting artefact, not motion. Excluded.", {}),
        ("173 — large anatomical RV-outflow-tract (RVOT) outlier inflating RV/EPI (LV normal) "
         "→ not a motion signal. Excluded.", {}),
        ("202 ≡ 203 — identical scores & alignment: a duplicate. One dropped.", {}),
        ("A frame-stepper tool (per-frame LV volume + interactive viewer) was built to "
         "verify ES picks; working cohort = 21 patients.", {"color": GREEN}),
    ],
    images=[img("ood_results", "patient_173.png")],
    caption="Example per-patient view (173): overlay | local-error heatmap | error spread. Its RV/EPI error is a localized RV-outflow-tract (RVOT) outlier.",
    notes="Shows scientific caution: we didn't just report 24/24. Two artefacts and a "
          "duplicate were removed on evidence, with tooling built to check ES-frame "
          "detection.",
)

slide(
    "Reading one patient — local vs. absolute error",
    body=[
        ("For each patient we render three things:", {"bold": True}),
        ("Overlay — the healthy-predicted (normative) ES vs the actual ES.", {"level": 1}),
        ("Local error heatmap — each actual-ES point coloured by its distance to the "
         "normative prediction: WHERE the motion is abnormal.", {"level": 1}),
        ("Error spread — the patient's per-point error distribution vs the healthy band: "
         "HOW abnormal overall.", {"level": 1}),
        ("This localises the deviation (e.g. basal/annular regions in mitral disease), "
         "not just a single number.", {}),
    ],
    images=[img("ood_results", "patient_218.png")],
    caption="Patient 218 — overlay, spatial error map (mm), and error-spread histogram against the healthy reference.",
    notes="Explain the per-patient panel the audience will see repeatedly. Local heatmap "
          "answers 'where', the histogram answers 'how much'.",
)

slide(
    "Motion phenotypes — per-region standardised error",
    banner="Error ÷ healthy floor per region → LV-dominant vs RV-dominant patterns",
    body=[
        ("Raw RV/EPI errors look worst — but those regions are intrinsically harder even "
         "in healthy hearts. So we divide each region's error by its healthy floor.", {}),
        ("A ratio > 1 = genuinely worse than healthy FOR THAT REGION; the largest ratio "
         "= the patient's dominant abnormal region.", {}),
        ("This surfaces phenotypes: some patients are LV-motion-dominant (e.g. 207, 232), "
         "others RV-dominant (e.g. 218, 198) — relevant for a mitral (LV-side) disease.", {"bold": True}),
    ],
    images=[img("ood_results", "recon_substructure_standardized.png")],
    caption="Left: per-region error ÷ healthy floor (dominant region boxed). Right: LV-vs-RV phenotype map (below diagonal = LV-dominant).",
    notes="This de-confounds the RV-is-hard baseline and gives interpretable subgroups — "
          "a bridge to the clinical correlation (Task 6).",
)

slide(
    "Honest caveats",
    body=[
        ("Domain shift: the healthy reference is synthetic atlas clouds; the disease data "
         "is real biv-me meshes. Part of '24/24 OOD' may be real-mesh vs synthetic, not "
         "disease. Fix: run REAL healthy biv-me cases through the same pipeline.", {"color": TERRA}),
        ("Linear atlas: healthy ED→ES is linear, so the VAE's non-linearity is exercised "
         "only on real deployment, not the synthetic training data.", {}),
        ("Biggest untapped fidelity lever: a correspondence-based per-point loss (our data "
         "HAS correspondence) — needs a decoder rewrite; scoped but deferred.", {}),
        ("Defensible now: continuous score ranking, within-cohort per-region phenotypes, "
         "and the motion-vs-shape dissociation.", {"color": GREEN}),
    ],
    notes="Critical for a research audience: state the limits plainly. The domain-shift "
          "control is the top validity task. Don't over-claim the binary detection.",
)

slide(
    "Summary & next steps",
    body=[
        ("Built a point-cloud VAE that learns normal ED→ES motion; diagnosis-led tuning "
         "took reconstruction from 7.2 → 1.94 mm (≈ published parity, sub-voxel median).", {"color": GREEN}),
        ("A full OOD pipeline (reconstruction + latent) is built and calibrated on healthy "
         "held-out data.", {"color": GREEN}),
        ("On the MVD cohort: strong MOTION abnormality (reconstruction) with near-normal "
         "resting SHAPE (latent) — the disease signature is in the contraction.", {"bold": True}),
        ("Next: (1) real-healthy biv-me domain-shift control; (2) correlate the OOD scores "
         "with clinical MAD/MVP / arrhythmia outcomes (Task 6); (3) the correspondence-loss "
         "decoder upgrade.", {}),
    ],
    notes="Close with the arc, the key finding, and the concrete roadmap. Deadlines: "
          "conference presentation 11 Aug 2026, report end Aug 2026.",
)

prs.save(str(OUT))
print(f"saved {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
