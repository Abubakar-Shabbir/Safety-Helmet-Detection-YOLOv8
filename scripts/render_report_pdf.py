#!/usr/bin/env python3
"""Render final_report.md (plain-text-with-dash-underlines format) to a PDF."""
import re
import sys
from fpdf import FPDF

src = sys.argv[1]
dst = sys.argv[2]

with open(src, encoding="utf-8") as f:
    raw_lines = f.read().splitlines()

# Sanitize to latin-1 safe characters for core PDF fonts
def clean(s):
    s = (s.replace("—", "-").replace("–", "-").replace("’", "'")
          .replace("‘", "'").replace("“", '"').replace("”", '"')
          .replace("→", "->").replace("≥", ">=").replace("≤", "<="))
    return s.encode("latin-1", errors="replace").decode("latin-1")

class ReportPDF(FPDF):
    def header(self):
        pass

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


pdf = ReportPDF(format="A4")
pdf.set_auto_page_break(auto=True, margin=18)
pdf.set_margins(18, 16, 18)
pdf.add_page()

i = 0
n = len(raw_lines)
first_block = True
while i < n:
    line = clean(raw_lines[i])
    nxt = clean(raw_lines[i + 1]) if i + 1 < n else ""

    if first_block and line.strip() and re.match(r"^=+$", nxt.strip() or ""):
        # Big title (first block: "TITLE" then "====")
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 20)
        pdf.set_text_color(20, 20, 20)
        pdf.multi_cell(0, 10, line.strip())
        i += 2
        first_block = False
        continue

    if line.strip() and re.match(r"^-{3,}$", nxt.strip() or ""):
        # Section heading: "N. TITLE" then "----"
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(15, 55, 110)
        pdf.multi_cell(0, 8, line.strip())
        pdf.set_draw_color(15, 55, 110)
        pdf.set_line_width(0.4)
        y = pdf.get_y()
        pdf.line(pdf.l_margin, y, 210 - pdf.r_margin, y)
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_text_color(0, 0, 0)
        i += 2
        continue

    if re.match(r"^=+$", line.strip()):
        i += 1
        continue

    if re.match(r"^REPORT STATUS", line.strip()):
        pdf.set_font("Helvetica", "BI", 11)
        pdf.set_text_color(160, 40, 40)
        pdf.multi_cell(0, 6, line)
        pdf.set_text_color(0, 0, 0)
        i += 1
        continue

    if "[PLACEHOLDER" in line:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "I", 10.5)
        pdf.set_text_color(160, 40, 40)
        pdf.multi_cell(0, 5.6, line)
        pdf.set_text_color(0, 0, 0)
        i += 1
        continue

    if line.strip() == "":
        pdf.ln(2)
        i += 1
        continue

    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 5.6, line)
    i += 1

pdf.output(dst)
print(f"Wrote {dst}")
