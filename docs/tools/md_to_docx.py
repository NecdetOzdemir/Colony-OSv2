"""Convert the Colony-OS plan markdown (limited subset) into a styled .docx."""
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def add_inline(par, text, bold=False):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`") and part.endswith("`"):
            run = par.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.bold = bold
        else:
            run = par.add_run(part)
            run.bold = bold


def shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def flush_table(doc, rows):
    rows = [r for r in rows if not re.fullmatch(r"\|?\s*:?-{3,}.*", r.strip())]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    if not cells:
        return
    ncol = len(cells[0])
    table = doc.add_table(rows=0, cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(cells):
        tr = table.add_row().cells
        for j in range(ncol):
            text = row[j] if j < len(row) else ""
            p = tr[j].paragraphs[0]
            add_inline(p, text, bold=(i == 0))
            for r in p.runs:
                r.font.size = Pt(9)
            if i == 0:
                shade(tr[j], "1F3864")
                for r in p.runs:
                    r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            elif i % 2 == 0:
                shade(tr[j], "EAF0F8")
    doc.add_paragraph()


def add_code(doc, lines):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    shade(cell, "F2F2F2")
    p = cell.paragraphs[0]
    for k, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        if k < len(lines) - 1:
            run.add_break()
    doc.add_paragraph()


def convert(src, dst):
    with open(src, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Cm(2)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    table_buf, code_buf, in_code = [], [], False
    for line in lines:
        if in_code:
            if line.startswith("```"):
                add_code(doc, code_buf)
                code_buf, in_code = [], False
            else:
                code_buf.append(line)
            continue
        if line.startswith("```"):
            in_code = True
            continue
        if line.startswith("|"):
            table_buf.append(line)
            continue
        if table_buf:
            flush_table(doc, table_buf)
            table_buf = []

        stripped = line.strip()
        if not stripped:
            continue
        if line.startswith("# "):
            h = doc.add_heading(stripped[2:], level=0)
            h.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("### "):
            h = doc.add_heading(level=3)
            add_inline(h, stripped[4:])
        elif line.startswith("## "):
            h = doc.add_heading(level=1 if "CHECKPOINT" not in line else 2)
            add_inline(h, stripped[3:])
        elif re.match(r"^\s*- ", line):
            indent = (len(line) - len(line.lstrip())) // 2
            style = "List Bullet" if indent == 0 else "List Bullet 2"
            add_inline(doc.add_paragraph(style=style), stripped[2:])
        else:
            add_inline(doc.add_paragraph(), stripped)

    if table_buf:
        flush_table(doc, table_buf)
    if code_buf:
        add_code(doc, code_buf)
    doc.save(dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: md_to_docx.py <input.md> <output.docx>")
    convert(sys.argv[1], sys.argv[2])
