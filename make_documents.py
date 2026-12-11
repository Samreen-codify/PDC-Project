"""Build the Word report and the PowerPoint presentation from measured results.

Every number in both documents is read from the files written by benchmark.py:

    results/results.csv          one row per (size, processes)
    results/sequential.csv       naive triple loop vs NumPy baseline
    results/load_balance.csv     per-rank compute times
    results/machine_info.json    CPU / cores / RAM / OS of the machine used
    results/*.png                the graphs

Nothing is typed in by hand, so re-running the benchmark on another laptop and
then ``python make_documents.py`` produces a report about *that* laptop.

Run:  python make_documents.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as PInches
from pptx.util import Pt as PPt

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPORT_DIR = HERE / "report"
FIG_DIR = REPORT_DIR / "figures"
SLIDES_DIR = HERE / "slides"

# Document palette
NAVY = RGBColor(0x14, 0x28, 0x4B)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
GREY = RGBColor(0x59, 0x59, 0x59)
PNAVY = PptxRGB(0x14, 0x28, 0x4B)
PACCENT = PptxRGB(0x2E, 0x75, 0xB6)
PGREY = PptxRGB(0x59, 0x59, 0x59)
PLIGHT = PptxRGB(0xEE, 0xF3, 0xF9)

AUTHOR = "Samreen"
COURSE = "CS-424 Parallel and Distributed Computing"
TITLE = "Distributed Matrix Multiplication using MPI"
SUBTITLE = "Row-block decomposition with Bcast, Scatterv, Gatherv and Reduce"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    df = pd.read_csv(RESULTS / "results.csv")
    seq = pd.read_csv(RESULTS / "sequential.csv")
    info = json.loads((RESULTS / "machine_info.json").read_text(encoding="utf-8"))
    balance_path = RESULTS / "load_balance.csv"
    balance = pd.read_csv(balance_path) if balance_path.exists() else pd.DataFrame()
    return df, seq, info, balance


def f4(value: float) -> str:
    return f"{value:.4f}"


def f2(value: float) -> str:
    return f"{value:.2f}"


def mpi_name(info: dict) -> str:
    """Pretty name of the MPI implementation detected by benchmark.py."""
    flavor = str(info.get("mpi_flavor", "")).lower()
    name = {"openmpi": "Open MPI", "msmpi": "MS-MPI", "mpich": "MPICH"}.get(flavor)
    if name:
        return name
    # machine_info.json written by an older benchmark.py may say "unknown"
    if str(info.get("os", "")).startswith("Windows"):
        return "MS-MPI"
    return flavor or "MPI"


def stats(df: pd.DataFrame, seq: pd.DataFrame) -> dict:
    """Pre-compute every number the text refers to."""
    seq_np = dict(zip(seq[seq["method"] == "numpy"]["size"], seq[seq["method"] == "numpy"]["time"]))
    seq_naive = dict(zip(seq[seq["method"] == "naive"]["size"], seq[seq["method"] == "naive"]["time"]))

    df = df.copy()
    df["comm_share"] = df["comm_time"] / df["total_time"]
    df["overhead_vs_seq"] = df["total_time"] / df["sequential_time"]

    sizes = sorted(df["size"].unique())
    procs = sorted(df["processes"].unique())
    best = df.loc[df["speedup"].idxmax()]
    largest = df[df["size"] == max(sizes)]

    # Amdahl serial fraction from the two-process measurement of the largest n.
    two = largest[largest["processes"] == 2]
    serial_fraction = None
    if not two.empty:
        speedup2 = float(two["speedup"].iloc[0])
        if speedup2 > 1:
            serial_fraction = (1 / speedup2 - 0.5) / 0.5

    return {
        "df": df,
        "seq_np": seq_np,
        "seq_naive": seq_naive,
        "sizes": sizes,
        "procs": procs,
        "best": best,
        "serial_fraction": serial_fraction,
        "largest": largest,
    }


# ---------------------------------------------------------------------------
# Diagrams
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, title, body="", fc="#2E75B6", tc="white", fs=9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            linewidth=0, facecolor=fc, zorder=2,
        )
    )
    if body:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                color=tc, fontsize=fs, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                color=tc, fontsize=fs - 1.5, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                color=tc, fontsize=fs, fontweight="bold", zorder=3)


def _arrow(ax, start, end, color="#14284B", style="-|>", lw=1.4, ls="-", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=11, linewidth=lw,
            linestyle=ls, color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
        )
    )


def make_architecture_diagram(path: Path) -> None:
    """Master/worker architecture: which matrix lives where and what is sent."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(1.55, 5.15, "Rank 0  (master)", ha="center", fontsize=11,
            fontweight="bold", color="#14284B")
    ax.text(7.95, 5.15, "Ranks 1 ... p-1  (workers)", ha="center", fontsize=11,
            fontweight="bold", color="#14284B")

    rows = [("A  (n × n)", 3.55, "#1F4E79"), ("B  (n × n)", 2.25, "#2E75B6"), ("C  (n × n)", 0.95, "#1F4E79")]
    for label, y, colour in rows:
        _box(ax, 0.45, y, 2.2, 0.85, label, fc=colour, fs=10)

    worker_x = [4.85, 6.35, 7.85, 9.35]
    labels = ["Rank 1", "Rank 2", "...", "Rank p-1"]
    for x, name in zip(worker_x, labels):
        if name == "...":
            ax.text(x + 0.65, 2.75, "⋮", ha="center", va="center", fontsize=18, color="#595959")
            continue
        ax.text(x + 0.65, 4.55, name, ha="center", fontsize=9, color="#595959")
        _box(ax, x, 3.55, 1.3, 0.85, "A block", "n/p rows", fc="#DEEAF6", tc="#14284B", fs=9)
        _box(ax, x, 2.25, 1.3, 0.85, "B copy", "full matrix", fc="#BDD7EE", tc="#14284B", fs=9)
        _box(ax, x, 0.95, 1.3, 0.85, "C block", "n/p rows", fc="#DEEAF6", tc="#14284B", fs=9)

    for x in worker_x:
        if x == 7.85:
            continue
        _arrow(ax, (2.65, 3.98), (x, 3.98), color="#1F4E79")
        _arrow(ax, (2.65, 2.68), (x, 2.68), color="#2E75B6")
        _arrow(ax, (x, 1.38), (2.65, 1.38), color="#1F4E79")

    ax.text(3.55, 4.15, "Scatterv(A)", fontsize=9, color="#1F4E79",
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(3.55, 2.85, "Bcast(B)", fontsize=9, color="#2E75B6",
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(3.55, 1.55, "Gatherv(C)", fontsize=9, color="#1F4E79",
            bbox=dict(fc="white", ec="none", pad=1.5))

    ax.annotate(
        "", xy=(9.95, 0.35), xytext=(0.6, 0.35),
        arrowprops=dict(arrowstyle="<|-|>", color="#C00000", lw=1.2, linestyle=(0, (4, 3))),
    )
    ax.text(5.3, 0.13, "Reduce(MAX compute time, SUM checksum)  +  MPI.Wtime() timings",
            ha="center", fontsize=9, color="#C00000")

    ax.text(0.45, 4.85, "A, B created once with a fixed seed", fontsize=8, color="#595959")
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_workflow_diagram(path: Path) -> None:
    """Step-by-step workflow of one measured iteration."""
    steps = [
        ("mpiexec -n p python mpi_matmul.py", "all ranks start; MPI_Init; rank and size are known"),
        ("Rank 0 creates A and B", "float64, np.random.default_rng(seed=42)"),
        ("COMM.Bcast(B, root=0)", "every rank receives the full B"),
        ("COMM.Scatterv(A)", "each rank receives its own row block of A"),
        ("local_C = local_A @ B", "BLAS work, no communication at all"),
        ("COMM.Gatherv(local_C)", "rank 0 rebuilds the full C from the blocks"),
        ("Reduce(MAX t_compute) + Reduce(SUM checksum)", "critical path time and global checksum"),
        ("Rank 0: np.allclose(C, A @ B)", "PASS / FAIL, then RESULT json for the benchmark"),
    ]
    fig, ax = plt.subplots(figsize=(10.0, 6.9))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 6.9)
    ax.axis("off")

    top = 6.7
    height = 0.62
    gap = 0.16
    for i, (title, body) in enumerate(steps):
        y = top - i * (height + gap) - height
        fc = "#1F4E79" if i in (0, 1, 7) else ("#2E75B6" if i in (2, 3, 5) else "#548235")
        _box(ax, 0.45, y, 8.3, height, title, body, fc=fc, fs=12.5)
        if i < len(steps) - 1:
            _arrow(ax, (4.6, y), (4.6, y - gap), color="#404040")

    region_top = top - 2 * (height + gap) + 0.05
    region_bottom = top - 7 * (height + gap) + 0.02
    ax.add_patch(
        FancyBboxPatch((9.0, region_bottom), 0.85, region_top - region_bottom,
                       boxstyle="round,pad=0.03,rounding_size=0.05",
                       linewidth=1.0, linestyle="--", edgecolor="#C00000", facecolor="none")
    )
    ax.text(9.42, (region_top + region_bottom) / 2, "all ranks\nin parallel",
            rotation=90, ha="center", va="center", fontsize=10, color="#C00000")

    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Word helpers
# ---------------------------------------------------------------------------
def shade_paragraph(paragraph, fill: str) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def add_field(paragraph, code: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = code
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    run.font.size = Pt(8)
    run.font.color.rgb = GREY


def setup_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12

    for name, size, colour in (
        ("Heading 1", 15, NAVY),
        ("Heading 2", 12, ACCENT),
        ("Title", 26, NAVY),
    ):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = colour
        style.paragraph_format.space_before = Pt(14)
        style.paragraph_format.space_after = Pt(6)

    section = doc.sections[0]
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.top_margin = Inches(0.9)
    section.bottom_margin = Inches(0.9)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run(f"{TITLE}  |  {COURSE}  |  page ")
    run.font.size = Pt(8)
    run.font.color.rgb = GREY
    add_field(footer, "PAGE")


def para(doc: Document, text: str, bold: bool = False, italic: bool = False,
         size: float | None = None, align=None, space_after: float | None = None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(2)
        # ``**bold**`` prefix support: text before the first colon is bolded.
        if "**" in item:
            parts = item.split("**")
            for i, part in enumerate(parts):
                run = p.add_run(part)
                run.bold = i % 2 == 1
        else:
            p.add_run(item)


def code_block(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    shade_paragraph(p, "F3F4F6")
    lines = text.strip("\n").split("\n")
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(8)
        if i < len(lines) - 1:
            run.add_break()


def table(doc: Document, headers: list[str], rows: list[list[str]],
          caption: str | None = None, font_size: float = 8.5) -> None:
    tbl = doc.add_table(rows=1, cols=len(headers))
    try:
        tbl.style = "Light Grid Accent 1"
    except KeyError:
        tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, head in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(head)
        run.bold = True
        run.font.size = Pt(font_size)
    for row in rows:
        cells = tbl.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(value))
            run.font.size = Pt(font_size)
    header_row = tbl.rows[0]
    tr_pr = header_row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)
    for row in tbl.rows:
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(caption)
        run.italic = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = GREY
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(doc: Document, path: Path, caption: str, width: float = 6.3) -> None:
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.5)
    run.font.color.rgb = GREY


# ---------------------------------------------------------------------------
# PowerPoint helpers
# ---------------------------------------------------------------------------
def _blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _rect(slide, x, y, w, h, colour):
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PInches(x), PInches(y),
                                   PInches(w), PInches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = colour
    shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _text(slide, x, y, w, h, text, size=18, bold=False, colour=PGREY,
          align=PP_ALIGN.LEFT, font="Calibri", italic=False):
    box = slide.shapes.add_textbox(PInches(x), PInches(y), PInches(w), PInches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(text.split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.size = PPt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = colour
        run.font.name = font
    return box


def _content_slide(prs: Presentation, title: str, number: int, subtitle: str | None = None):
    slide = _blank(prs)
    _text(slide, 0.55, 0.30, 12.2, 0.8, title, size=30, bold=True, colour=PNAVY)
    _rect(slide, 0.58, 1.10, 1.6, 0.07, PACCENT)
    if subtitle:
        _text(slide, 0.58, 1.22, 12.2, 0.4, subtitle, size=15, colour=PGREY, italic=True)
    _text(slide, 0.55, 7.05, 9.0, 0.3, f"{TITLE}  |  {COURSE}", size=10, colour=PGREY)
    _text(slide, 11.9, 7.05, 0.9, 0.3, str(number), size=10, colour=PGREY,
          align=PP_ALIGN.RIGHT)
    return slide


def _bullets(slide, x, y, w, h, items, size=17, spacing=10):
    """Bullet list. A "|" splits a short bold lead-in from the explanation."""
    box = slide.shapes.add_textbox(PInches(x), PInches(y), PInches(w), PInches(h))
    frame = box.text_frame
    frame.word_wrap = True
    for i, item in enumerate(items):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = PPt(spacing)
        p.line_spacing = 1.05
        bullet = p.add_run()
        bullet.text = "▪  "
        bullet.font.size = PPt(size)
        bullet.font.color.rgb = PACCENT
        bullet.font.name = "Calibri"
        if "|" in item:
            head, tail = item.split("|", 1)
            head = head.rstrip()
            run = p.add_run()
            run.text = head
            run.font.size = PPt(size)
            run.font.bold = True
            run.font.color.rgb = PNAVY
            run.font.name = "Calibri"
            rest = p.add_run()
            rest.text = tail
            rest.font.size = PPt(size)
            rest.font.color.rgb = PGREY
            rest.font.name = "Calibri"
        else:
            run = p.add_run()
            run.text = item
            run.font.size = PPt(size)
            run.font.color.rgb = PGREY
            run.font.name = "Calibri"
    return box


def _picture(slide, path, x, y, width):
    return slide.shapes.add_picture(str(path), PInches(x), PInches(y), width=PInches(width))


def _caption(slide, x, y, w, text):
    _text(slide, x, y, w, 0.4, text, size=11, colour=PGREY, italic=True,
          align=PP_ALIGN.CENTER)


def _table(slide, x, y, w, headers, rows, col_widths, font=12, row_height=0.42):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), PInches(x), PInches(y),
                                   PInches(w), PInches(row_height * (len(rows) + 1)))
    tbl = shape.table
    for i, width in enumerate(col_widths):
        tbl.columns[i].width = PInches(width)
    for i, head in enumerate(headers):
        cell = tbl.cell(0, i)
        cell.text = ""
        cell.fill.solid()
        cell.fill.fore_color.rgb = PNAVY
        cell.margin_left = PInches(0.08)
        cell.margin_right = PInches(0.08)
        run = cell.text_frame.paragraphs[0].add_run()
        run.text = head
        run.font.size = PPt(font)
        run.font.bold = True
        run.font.color.rgb = PptxRGB(0xFF, 0xFF, 0xFF)
        run.font.name = "Calibri"
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            cell.fill.solid()
            cell.fill.fore_color.rgb = PLIGHT if r % 2 else PptxRGB(0xFF, 0xFF, 0xFF)
            cell.margin_left = PInches(0.08)
            cell.margin_right = PInches(0.08)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = str(value)
            run.font.size = PPt(font)
            run.font.color.rgb = PGREY
            run.font.name = "Calibri"
    return tbl


def _code_box(slide, x, y, w, h, code, size=11):
    _rect(slide, x, y, w, h, PptxRGB(0xF3, 0xF4, 0xF6))
    box = slide.shapes.add_textbox(PInches(x + 0.12), PInches(y + 0.08),
                                   PInches(w - 0.24), PInches(h - 0.16))
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(code.strip("\n").split("\n")):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.space_after = PPt(0)
        run = p.add_run()
        run.text = line if line else " "
        run.font.size = PPt(size)
        run.font.name = "Consolas"
        run.font.color.rgb = PNAVY


def _notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    global AUTHOR, COURSE, TITLE, SUBTITLE

    parser = argparse.ArgumentParser(
        description="Rebuild report/Project_Report.docx and slides/Presentation.pptx "
                    "from the measured results.",
        epilog="The title page takes its text from AUTHOR, COURSE and TITLE below; the "
               "options override them for one run, e.g. "
               "--author \"Full Name (roll 21CS001)\".",
    )
    parser.add_argument("--author", help="name shown on the title page and slide footers")
    parser.add_argument("--course", help="course line on the title page")
    parser.add_argument("--title", help="project title")
    args = parser.parse_args()
    AUTHOR = args.author or AUTHOR
    COURSE = args.course or COURSE
    TITLE = args.title or TITLE

    # Imported here so the builders can import this module's helpers without a
    # circular import at start-up.
    from report_builder import build_report
    from slides_builder import build_slides

    REPORT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SLIDES_DIR.mkdir(exist_ok=True)

    df, seq, info, balance = load_data()
    make_architecture_diagram(FIG_DIR / "architecture.png")
    make_workflow_diagram(FIG_DIR / "workflow.png")
    print("diagrams:", FIG_DIR)

    print("report:", build_report(df, seq, info, balance))
    print("slides:", build_slides(df, seq, info, balance))


if __name__ == "__main__":
    main()
