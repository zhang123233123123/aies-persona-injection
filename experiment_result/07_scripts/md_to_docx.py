"""
Convert analysis_and_results_full.md → analysis_and_results.docx
with embedded PNG figures and CHI-style formatting.
"""
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import re, os

MD  = os.path.join(os.path.dirname(__file__), "../05_analysis/reports/analysis_and_results_full.md")
OUT = os.path.join(os.path.dirname(__file__), "../05_analysis/reports/analysis_and_results.docx")
# Images are referenced relative to the reports/ folder
IMG_BASE = os.path.join(os.path.dirname(__file__), "../05_analysis/reports")

# ── document setup ────────────────────────────────────────────────────────────
doc = Document()
for section in doc.sections:
    section.top_margin    = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin   = Inches(1.25)
    section.right_margin  = Inches(1.25)

normal = doc.styles['Normal']
normal.font.name = 'Calibri'
normal.font.size = Pt(11)

# ── helper: inline bold / code ────────────────────────────────────────────────
def apply_inline(para, text):
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text):
        if part.startswith('**') and part.endswith('**'):
            run = para.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('`') and part.endswith('`'):
            run = para.add_run(part[1:-1])
            run.font.name = 'Courier New'
            run.font.size = Pt(9.5)
        else:
            para.add_run(part)

# ── helper: markdown table → docx table ──────────────────────────────────────
def add_table_from_lines(table_lines):
    data = []
    for line in table_lines:
        if re.match(r'\s*\|[-: |]+\|\s*$', line):
            continue  # separator
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        data.append(cells)
    if not data:
        return
    ncols = max(len(r) for r in data)
    tbl = doc.add_table(rows=len(data), cols=ncols)
    tbl.style = 'Table Grid'
    for ri, row in enumerate(data):
        for ci, txt in enumerate(row):
            if ci >= ncols:
                break
            cell = tbl.cell(ri, ci)
            cell.text = ''
            para = cell.paragraphs[0]
            apply_inline(para, txt)
            for run in para.runs:
                run.font.size = Pt(9.5)
                if ri == 0:
                    run.bold = True
            if ri == 0:
                tc   = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd  = OxmlElement('w:shd')
                shd.set(qn('w:val'),   'clear')
                shd.set(qn('w:color'), 'auto')
                shd.set(qn('w:fill'),  'D9E1F2')
                tcPr.append(shd)
    doc.add_paragraph()

# ── helper: horizontal rule ───────────────────────────────────────────────────
def add_hr():
    p   = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bot  = OxmlElement('w:bottom')
    bot.set(qn('w:val'),   'single')
    bot.set(qn('w:sz'),    '6')
    bot.set(qn('w:space'), '1')
    bot.set(qn('w:color'), 'AAAAAA')
    pBdr.append(bot)
    pPr.append(pBdr)

# ── main parse loop ───────────────────────────────────────────────────────────
with open(MD, encoding='utf-8') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    raw     = lines[i].rstrip('\n')
    stripped = raw.strip()

    # blank line
    if not stripped:
        i += 1
        continue

    # heading 3 (must check before 2 and 1)
    if stripped.startswith('### '):
        doc.add_heading(stripped[4:], level=3)
        i += 1
        continue

    # heading 2
    if stripped.startswith('## '):
        doc.add_heading(stripped[3:], level=2)
        i += 1
        continue

    # heading 1
    if stripped.startswith('# '):
        doc.add_heading(stripped[2:], level=1)
        i += 1
        continue

    # horizontal rule
    if re.match(r'^-{3,}$', stripped):
        add_hr()
        i += 1
        continue

    # image  ![alt](rel/path.png)
    img_m = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', stripped)
    if img_m:
        rel = img_m.group(2)
        abs_path = os.path.normpath(os.path.join(IMG_BASE, rel))
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if os.path.isfile(abs_path):
            p.add_run().add_picture(abs_path, width=Inches(5.8))
        else:
            p.add_run(f'[IMAGE NOT FOUND: {rel}]').italic = True
        i += 1
        continue

    # markdown table block
    if stripped.startswith('|'):
        tbl_lines = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            tbl_lines.append(lines[i].rstrip('\n'))
            i += 1
        add_table_from_lines(tbl_lines)
        continue

    # figure caption line  **Figure N.** …
    if re.match(r'^\*\*Figure\s+\d+', stripped):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after  = Pt(10)
        apply_inline(p, stripped)
        for run in p.runs:
            run.font.size   = Pt(9)
            run.font.italic = True
        i += 1
        continue

    # bullet / numbered list
    if stripped.startswith('- ') or re.match(r'^\d+\.\s', stripped):
        text = re.sub(r'^[-\d]+\.?\s+', '', stripped)
        p = doc.add_paragraph(style='List Bullet')
        apply_inline(p, text)
        for run in p.runs:
            run.font.size = Pt(11)
        i += 1
        continue

    # normal paragraph
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    apply_inline(p, stripped)
    i += 1

doc.save(OUT)
print(f"Saved → {OUT}")
