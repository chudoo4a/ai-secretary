from __future__ import annotations

import io
import os
import re
from typing import Any

from docx import Document
from docx.shared import Pt
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer


def _md_lines(text: str) -> list[str]:
    return (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")


def markdown_to_docx_bytes(markdown: str, title: str = "Отчёт") -> bytes:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    lines = _md_lines(markdown)
    used_title = False
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        s = line.strip()
        if not s:
            i += 1
            continue
        if s.startswith("# "):
            doc.add_heading(s[2:].strip() or title, level=0)
            used_title = True
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
        elif s.startswith("- ") or s.startswith("* "):
            items = []
            while i < len(lines):
                ls = lines[i].strip()
                if not (ls.startswith("- ") or ls.startswith("* ")):
                    break
                items.append(ls[2:].strip())
                i += 1
            for it in items:
                doc.add_paragraph(it, style="List Bullet")
            continue
        elif re.match(r"^\d+\.\s+", s):
            items = []
            while i < len(lines):
                ls = lines[i].strip()
                m = re.match(r"^\d+\.\s+(.*)$", ls)
                if not m:
                    break
                items.append(m.group(1).strip())
                i += 1
            for it in items:
                doc.add_paragraph(it, style="List Number")
            continue
        else:
            doc.add_paragraph(s)
        i += 1
    if not used_title and title:
        # keep as-is; title usually in markdown
        pass
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _esc(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _register_cyrillic_font() -> tuple[str, str, bool]:
    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans", "DejaVuSans-Bold"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "LiberationSans", "LiberationSans-Bold"),
        ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", "NotoSans", "NotoSans-Bold"),
    ]
    for regular, bold, reg_name, bold_name in candidates:
        try:
            if not (os.path.exists(regular) and os.path.exists(bold)):
                continue
            if reg_name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(reg_name, regular))
            if bold_name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(bold_name, bold))
            return reg_name, bold_name, True
        except Exception:
            continue
    # Fallback - may not support Cyrillic.
    return "Helvetica", "Helvetica-Bold", False


def markdown_to_pdf_bytes(markdown: str, title: str = "Отчёт") -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm, title=title)
    font_regular, font_bold, unicode_ok = _register_cyrillic_font()
    if not unicode_ok and re.search(r"[А-Яа-яЁё]", markdown or ""):
        raise RuntimeError("PDF export: не найден Unicode-шрифт с поддержкой кириллицы (установите DejaVu/Liberation/Noto)")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyRU", parent=styles["Normal"], fontName=font_regular, fontSize=10.5, leading=14, spaceAfter=6))
    styles.add(ParagraphStyle(name="H1RU", parent=styles["Heading1"], fontName=font_bold, fontSize=16, leading=20, spaceAfter=10))
    styles.add(ParagraphStyle(name="H2RU", parent=styles["Heading2"], fontName=font_bold, fontSize=13, leading=17, spaceAfter=8))
    styles.add(ParagraphStyle(name="H3RU", parent=styles["Heading3"], fontName=font_bold, fontSize=11.5, leading=15, spaceAfter=6))
    story: list[Any] = []
    lines = _md_lines(markdown)
    i = 0
    while i < len(lines):
        raw = lines[i].rstrip()
        s = raw.strip()
        if not s:
            i += 1
            continue
        if s.startswith("# "):
            story.append(Paragraph(_esc(s[2:].strip() or title), styles["H1RU"]))
        elif s.startswith("## "):
            story.append(Paragraph(_esc(s[3:].strip()), styles["H2RU"]))
        elif s.startswith("### "):
            story.append(Paragraph(_esc(s[4:].strip()), styles["H3RU"]))
        elif s.startswith("- ") or s.startswith("* "):
            items = []
            while i < len(lines):
                ls = lines[i].strip()
                if not (ls.startswith("- ") or ls.startswith("* ")):
                    break
                items.append(ListItem(Paragraph(_esc(ls[2:].strip()), styles["BodyRU"])))
                i += 1
            story.append(ListFlowable(items, bulletType="bullet", leftIndent=10))
            story.append(Spacer(1, 4))
            continue
        elif re.match(r"^\d+\.\s+", s):
            items = []
            while i < len(lines):
                ls = lines[i].strip()
                m = re.match(r"^\d+\.\s+(.*)$", ls)
                if not m:
                    break
                items.append(ListItem(Paragraph(_esc(m.group(1).strip()), styles["BodyRU"])))
                i += 1
            story.append(ListFlowable(items, bulletType="1", leftIndent=12))
            story.append(Spacer(1, 4))
            continue
        else:
            story.append(Paragraph(_esc(s).replace("\n", "<br/>"), styles["BodyRU"]))
        i += 1
    if not story:
        story.append(Paragraph(_esc(title), styles["H1RU"]))
    doc.build(story)
    return buf.getvalue()
