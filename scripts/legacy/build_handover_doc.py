"""Build the project handover Word document from ``scripts/handover_content.md``.

The handover document replaces the written report that was not completed: it
records every decision taken in the project, the reasoning and literature behind
it, the files involved, and the results (including those never presented).

The prose lives in ``scripts/handover_content.md`` in a small markup so it can be
edited without touching rendering code. This script parses that file and emits a
formatted ``.docx`` with a contents page, headings, tables, shaded code blocks,
callouts and embedded figures.

Markup understood
-----------------
``# Title``                    document title (first line only)
``## 1. Section``              Heading 1          ``### 1.1 Sub``   Heading 2
``#### 1.1.1 Sub-sub``         Heading 3
``TITLEPAGE`` / ``HEADER``     full title page (+ page break), or a compact title block
``TOC``                        insert the contents page (built from the headings)
``PAGEBREAK``                  page break
``COMPACT``                    tighter type and margins (short documents with a page budget)
``FIG: <path> | <caption>``    figure + auto-numbered caption (path is repo-relative)
``TABLE:`` then ``| a | b |``  pipe table; the first row is the header
``> text``                     shaded callout paragraph
```` ``` ````                  fenced block -> monospace shaded code
``- item``                     bullet
``META: key | value``          title-page metadata row

Inline ``**bold**``, ``*italic*`` and ``` `code` ``` are supported.

Edits belong in the markdown source, not in the .docx: the Word file is generated, so
anything typed into it is lost on the next build. The builder fingerprints what it
writes and refuses to overwrite a document that has changed since (``--force``
overrides, keeping a timestamped copy).

Run from the repo root::

    .venv\\Scripts\\python.exe scripts\\build_handover_doc.py
    .venv\\Scripts\\python.exe scripts\\build_handover_doc.py --out custom_name.docx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent.parent
CONTENT = ROOT / "scripts" / "legacy" / "handover_content.md"
DEFAULT_OUT = ROOT / "SSCP_PointVAE_MVD_project_handover.docx"
STAMPS = ROOT / "scripts" / "legacy" / ".docbuild_stamps.json"

NAVY = RGBColor(0x1F, 0x33, 0x64)
SLATE = RGBColor(0x44, 0x4C, 0x5A)
GREY = RGBColor(0x66, 0x66, 0x66)
RULE = "D9DDE3"
CODE_BG = "F2F3F5"
CALL_BG = "EEF2F9"
HEAD_BG = "1F3364"


# --------------------------------------------------------------------------- #
# low-level docx helpers
# --------------------------------------------------------------------------- #
def shade(element, fill: str) -> None:
    """Apply a solid background fill to a paragraph or table cell."""
    pr = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


def border(paragraph, side: str = "left", size: int = 18, color: str = "1F3364") -> None:
    """Draw a single border on one side of a paragraph."""
    pr = paragraph._p.get_or_add_pPr()
    bdr = pr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = OxmlElement("w:pBdr")
        pr.append(bdr)
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:space"), "8")
    el.set(qn("w:color"), color)
    bdr.append(el)


def add_page_numbers(doc: Document) -> None:
    """Footer with a centred ``Page N`` field."""
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Page ")
    run.font.size = Pt(8)
    run.font.color.rgb = GREY
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p._p.append(fld)


def inline(paragraph, text: str, size: float = 10.5, color=None, bold: bool = False) -> None:
    """Add text to ``paragraph``, honouring **bold**, *italic* and `code`."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        run = paragraph.add_run()
        if tok.startswith("**") and tok.endswith("**"):
            run.text = tok[2:-2]
            run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run.text = tok[1:-1]
            run.font.name = "Consolas"
            run.font.size = Pt(size - 1.0)
            run.font.color.rgb = RGBColor(0x8A, 0x1F, 0x4A)
        elif tok.startswith("*") and tok.endswith("*"):
            run.text = tok[1:-1]
            run.italic = True
        else:
            run.text = tok
        if run.font.size is None:
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color
        if bold:
            run.bold = True


# --------------------------------------------------------------------------- #
# block renderers
# --------------------------------------------------------------------------- #
def style_document(doc: Document, compact: bool = False) -> None:
    """Base styles. ``compact`` tightens type and margins for the short
    companion documents, which have a hard page budget."""
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.6 if compact else 10.5)
    normal.paragraph_format.space_after = Pt(3.8 if compact else 7)
    normal.paragraph_format.line_spacing = 1.0 if compact else 1.12

    for name, size, color, before, after in (
        ("Heading 1", 17, NAVY, 20, 8),
        ("Heading 2", 13, NAVY, 15, 5),
        ("Heading 3", 11.5, SLATE, 11, 4),
    ):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True

    for sec in doc.sections:
        sec.top_margin = Inches(0.55 if compact else 0.9)
        sec.bottom_margin = Inches(0.55 if compact else 0.9)
        sec.left_margin = Inches(0.8 if compact else 1.0)
        sec.right_margin = Inches(0.8 if compact else 1.0)


def title_page(doc: Document, title: str, subtitle: str, meta: list[tuple[str, str]]) -> None:
    doc.add_paragraph()
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(title)
    run.font.size = Pt(26)
    run.font.bold = True
    run.font.color.rgb = NAVY

    p = doc.add_paragraph()
    run = p.add_run(subtitle)
    run.font.size = Pt(13)
    run.font.color.rgb = SLATE
    p.paragraph_format.space_after = Pt(18)

    rule = doc.add_paragraph()
    border(rule, "bottom", size=12, color=RULE)
    rule.paragraph_format.space_after = Pt(16)

    tbl = doc.add_table(rows=0, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    for key, val in meta:
        row = tbl.add_row().cells
        row[0].width = Inches(1.6)
        row[1].width = Inches(4.9)
        kp = row[0].paragraphs[0]
        inline(kp, key, size=10, color=GREY, bold=True)
        vp = row[1].paragraphs[0]
        inline(vp, val, size=10)
        for cell in row:
            cell.paragraphs[0].paragraph_format.space_after = Pt(3)
    doc.add_page_break()


def compact_header(doc: Document, title: str, subtitle: str, meta: list[tuple[str, str]]) -> None:
    """Title block with no page break — for the short companion documents,
    where a full title page would cost a page of a strict budget."""
    p = doc.add_paragraph()
    run = p.add_run(title)
    run.font.size = Pt(18)
    run.font.bold = True
    run.font.color.rgb = NAVY
    p.paragraph_format.space_after = Pt(1)

    if subtitle:
        p = doc.add_paragraph()
        run = p.add_run(subtitle)
        run.font.size = Pt(10.5)
        run.font.color.rgb = SLATE
        p.paragraph_format.space_after = Pt(4)

    for key, val in meta:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(1)
        inline(p, key + ": ", size=8.5, color=GREY, bold=True)
        inline(p, val, size=8.5, color=SLATE)

    rule = doc.add_paragraph()
    border(rule, "bottom", size=12, color=RULE)
    rule.paragraph_format.space_after = Pt(10)
    rule.paragraph_format.space_before = Pt(2)


def contents_page(doc: Document, headings: list[tuple[int, str]]) -> None:
    p = doc.add_paragraph()
    run = p.add_run("Contents")
    run.font.size = Pt(17)
    run.font.bold = True
    run.font.color.rgb = NAVY
    p.paragraph_format.space_after = Pt(10)

    for level, text in headings:
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.left_indent = Inches(0.0 if level == 1 else 0.28 * (level - 1))
        inline(para, text, size=10.5 if level == 1 else 10, bold=(level == 1))
    doc.add_page_break()


def code_block(doc: Document, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(6 if i == 0 else 0)
        p.paragraph_format.left_indent = Inches(0.12)
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(8.8)
        shade(p._p, CODE_BG)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(8)


def callout(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.1)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(9)
    shade(p._p, CALL_BG)
    border(p, "left", size=18, color=HEAD_BG)
    inline(p, text, size=10)


def pipe_table(doc: Document, rows: list[list[str]]) -> None:
    header, body = rows[0], rows[1:]
    tbl = doc.add_table(rows=1, cols=len(header))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(tbl.rows[0].cells, header):
        shade(cell._tc, HEAD_BG)
        para = cell.paragraphs[0]
        para.paragraph_format.space_after = Pt(2)
        inline(para, text, size=9, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)
    for r in body:
        cells = tbl.add_row().cells
        for cell, text in zip(cells, r):
            para = cell.paragraphs[0]
            para.paragraph_format.space_after = Pt(2)
            inline(para, text, size=9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def downscaled(src: Path, max_px: int = 1700) -> Path:
    """Return ``src``, or a cached copy shrunk to ``max_px`` wide.

    Figures are placed at 6.1 inches, so anything beyond ~1700 px adds file size
    without adding print resolution. Several source renders are 4000 px wide and
    dominate the document size. Falls back to the original if Pillow is absent.
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a matplotlib dependency
        return src
    cache = ROOT / "checkpoints" / "_handover_figs"
    cache.mkdir(parents=True, exist_ok=True)
    # Several runs share figure names (beetz_style.png, recon_honest.png, ...), so the
    # cache key must include the full path or one run's figure silently replaces another's.
    tag = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:10]
    dst = cache / f"{src.stem}_{tag}_{max_px}.png"
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    with Image.open(src) as im:
        if im.width <= max_px:
            return src
        height = round(im.height * max_px / im.width)
        im.convert("RGB").resize((max_px, height), Image.LANCZOS).save(dst, optimize=True)
    return dst


def figure(doc: Document, path: str, caption: str, number: int) -> None:
    full = (ROOT / path).resolve()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    if full.exists():
        p.add_run().add_picture(str(downscaled(full)), width=Inches(6.1))
    else:  # keep the document buildable from a partial checkout
        inline(p, f"[ figure placeholder — file not found: {path} ]", size=10, color=GREY)
        shade(p._p, CODE_BG)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(12)
    run = cap.add_run(f"Figure {number}. ")
    run.font.size = Pt(8.8)
    run.font.bold = True
    run.font.color.rgb = SLATE
    inline(cap, f"{caption}  [{path}]", size=8.8, color=SLATE)


# --------------------------------------------------------------------------- #
# parse + build
# --------------------------------------------------------------------------- #
def collect_headings(lines: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    fenced = False
    for line in lines:
        if line.startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        for prefix, level in (("#### ", 3), ("### ", 2), ("## ", 1)):
            if line.startswith(prefix):
                out.append((level, line[len(prefix):].strip()))
                break
    return out


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stamps() -> dict[str, str]:
    try:
        return json.loads(STAMPS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def guard_output(out_path: Path, force: bool) -> None:
    """Refuse to clobber a document that was edited outside this builder.

    The .docx is generated from the markdown source, so anything typed into it in
    Word is lost on the next rebuild. We fingerprint every file we write; if the
    file on disk no longer matches that fingerprint, someone has edited it and the
    rebuild stops. A file we have no record of is backed up rather than trusted.
    """
    if not out_path.exists():
        return
    recorded = _stamps().get(out_path.name)
    if recorded == _digest(out_path):
        return  # untouched since we wrote it
    if force:
        backup = out_path.with_name(
            f"{out_path.stem}.edited-{datetime.now():%Y%m%d-%H%M%S}{out_path.suffix}")
        shutil.copy2(out_path, backup)
        print(f"WARNING: {out_path.name} had outside edits; copied to {backup.name}")
        return
    where = "was edited outside this builder" if recorded else "was not written by this builder"
    raise SystemExit(
        f"refusing to overwrite {out_path.name}: it {where}.\n"
        f"  Those changes live only in the .docx and would be lost - the document is\n"
        f"  generated from {STAMPS.parent.name}/*_content.md, so edits belong there.\n"
        f"  Re-run with --force to overwrite (a timestamped copy is kept first)."
    )


def record_output(out_path: Path) -> None:
    """Fingerprint a freshly written document so the next run can detect edits."""
    stamps = _stamps()
    stamps[out_path.name] = _digest(out_path)
    STAMPS.write_text(json.dumps(stamps, indent=2, sort_keys=True), encoding="utf-8")


def build(content_path: Path, out_path: Path) -> Path:
    raw = content_path.read_text(encoding="utf-8").splitlines()
    compact = any(line.strip() == "COMPACT" for line in raw)
    doc = Document()
    style_document(doc, compact=compact)
    if not compact:
        add_page_numbers(doc)

    headings = collect_headings(raw)
    fig_n = 0
    meta: list[tuple[str, str]] = []
    title = subtitle = ""
    i = 0
    while i < len(raw):
        line = raw[i].rstrip()
        stripped = line.strip()

        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
        elif stripped.startswith("SUBTITLE: "):
            subtitle = stripped[len("SUBTITLE: "):].strip()
        elif stripped.startswith("META: "):
            key, _, val = stripped[len("META: "):].partition("|")
            meta.append((key.strip(), val.strip()))
        elif stripped == "TITLEPAGE":
            title_page(doc, title, subtitle, meta)
        elif stripped == "HEADER":
            compact_header(doc, title, subtitle, meta)
        elif stripped == "TOC":
            contents_page(doc, headings)
        elif stripped == "PAGEBREAK":
            doc.add_page_break()
        elif stripped == "COMPACT":
            pass  # handled before styling
        elif stripped.startswith("#### "):
            doc.add_heading(stripped[5:].strip(), level=3)
        elif stripped.startswith("### "):
            doc.add_heading(stripped[4:].strip(), level=2)
        elif stripped.startswith("## "):
            doc.add_heading(stripped[3:].strip(), level=1)
        elif stripped.startswith("FIG: "):
            path, _, caption = stripped[len("FIG: "):].partition("|")
            fig_n += 1
            figure(doc, path.strip(), caption.strip(), fig_n)
        elif stripped == "TABLE:":
            rows = []
            i += 1
            while i < len(raw) and raw[i].strip().startswith("|"):
                cells = [c.strip() for c in raw[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            pipe_table(doc, rows)
            continue
        elif stripped.startswith("```"):
            block = []
            i += 1
            while i < len(raw) and not raw[i].strip().startswith("```"):
                block.append(raw[i])
                i += 1
            code_block(doc, block)
        elif stripped.startswith("> "):
            callout(doc, stripped[2:].strip())
        elif stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.left_indent = Inches(0.3)
            inline(p, stripped[2:].strip())
        elif stripped:
            p = doc.add_paragraph()
            inline(p, stripped)
        i += 1

    doc.save(str(out_path))
    record_output(out_path)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--content", default=str(CONTENT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true",
                    help="overwrite a document that was edited outside this builder "
                         "(a timestamped copy of it is kept first)")
    args = ap.parse_args()
    out_path = Path(args.out)
    guard_output(out_path, args.force)
    out = build(Path(args.content), out_path)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
