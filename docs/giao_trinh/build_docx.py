"""Dựng giáo trình dạng Word từ giao_trinh.md (công thức là ảnh PNG đã vẽ sẵn trong --eq-dir).

    third_party/.venv-docx/bin/python docs/giao_trinh/build_docx.py --eq-dir <thư mục eqNN_M.png>
"""
import argparse
import re
import struct
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")


def add_runs(par, text):
    text = text.replace("\\_", "_").replace("\\[", "[").replace("\\]", "]").replace("&#91;", "[")
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(10)
        elif tok.startswith("["):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok)
            r = par.add_run(m.group(1))
            r.font.color.rgb = RGBColor(0x0B, 0x6E, 0x8A)
            r.underline = True
        elif tok.startswith("*") and len(tok) > 2:
            par.add_run(tok[1:-1]).italic = True
        else:
            par.add_run(tok)


def shade(cell, hex_):
    tc = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:fill"), hex_)
    tc.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(HERE / "giao_trinh.md"))
    ap.add_argument("--eq-dir", required=True)
    ap.add_argument("--out", default=str(HERE / "Giao_trinh_WaRS.docx"))
    args = ap.parse_args()

    lines = Path(args.md).read_text().splitlines()
    eq_dir = Path(args.eq_dir)
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.2))
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.line_spacing = 1.25
    width = sec.page_width - sec.left_margin - sec.right_margin

    i, eq = 0, 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```latex"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            for k in sorted(eq_dir.glob(f"eq{eq:02d}_*.png")):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                w_px = struct.unpack(">I", k.read_bytes()[16:20])[0]  # chiều rộng trong header PNG
                p.add_run().add_picture(str(k), width=min(width, Cm(w_px / 300 * 2.54 * 0.95)))
            eq += 1
            i = j + 1
            continue
        if ln.startswith("# "):
            h = doc.add_heading(ln[2:], 0)
        elif ln.startswith("## "):
            doc.add_heading(ln[3:], 1)
        elif ln.startswith("&#91;image:"):
            doc.add_picture(str(ROOT / "paper/figs/arch.png"), width=width)
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run(re.sub(r"^&#91;image:\s*|\\\]$", "", ln))
            r.italic = True
            r.font.size = Pt(10)
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split(" | ")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.style = "Table Grid"
            for r, cells in enumerate(rows):
                for c, txt in enumerate(cells):
                    cell = t.cell(r, c)
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(0)
                    par.paragraph_format.line_spacing = 1.0
                    add_runs(par, txt)
                    for run in par.runs:
                        run.font.size = Pt(10.5)
                        if r == 0:
                            run.bold = True
                    if r == 0:
                        shade(cell, "E7F1FB")
            doc.add_paragraph()
            continue
        elif re.match(r"^- \[ \] ", ln):
            add_runs(doc.add_paragraph(style="List Bullet"), "☐ " + ln[6:])
        elif ln.startswith("- "):
            add_runs(doc.add_paragraph(style="List Bullet"), ln[2:])
        elif re.match(r"^\d+\. ", ln):
            add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", ln))
        elif ln.strip():
            add_runs(doc.add_paragraph(), ln)
        i += 1
    doc.save(args.out)
    print(f"{eq} công thức → {args.out}")


if __name__ == "__main__":
    main()
