"""
Converts a report (Markdown-ish text with [n] citation markers) plus its
citations list into an actual downloadable PDF — generated server-side with
reportlab, so the button gives a real one-click file download instead of
relying on the browser's print dialog.
"""

import io
import re
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem,
)

INK = colors.HexColor("#23201a")
MUTED = colors.HexColor("#6f6a5c")
AMBER = colors.HexColor("#8a5a1e")


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _inline_markup(text: str, citation_numbers_present: set) -> str:
    """
    Escapes text, then re-applies **bold** and [n] citation markers as
    reportlab paragraph XML — same escape-first-then-inject approach used
    on the frontend, so raw '<' or '&' in source text can't break the markup.
    """
    escaped = _xml_escape(text)
    escaped = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", escaped)

    def citation_sub(match):
        n = match.group(1)
        if int(n) not in citation_numbers_present:
            return ""
        # Font bumped from 7→9pt: the old size made the clickable area only
        # ~8x8 points, easy to miss with a cursor even though the link itself
        # was technically valid. This trades a little visual subtlety for an
        # actually-usable click target.
        return f'<link href="#src{n}" color="#8a5a1e"><super><font size="9">[{n}]</font></super></link>'

    escaped = re.sub(r"\[(\d+)\]", citation_sub, escaped)
    return escaped


def _build_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=18, textColor=INK, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "ReportH2", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=13, textColor=INK, spaceBefore=16, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        "ReportH3", parent=styles["Heading3"], fontName="Helvetica-Bold",
        fontSize=11.5, textColor=INK, spaceBefore=12, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        "ReportBody", parent=styles["Normal"], fontName="Helvetica",
        fontSize=10, textColor=INK, leading=15, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "ReportBullet", parent=styles["Normal"], fontName="Helvetica",
        fontSize=10, textColor=INK, leading=14,
    ))
    styles.add(ParagraphStyle(
        "SourcesHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=10, textColor=MUTED, spaceBefore=20, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        "SourceItem", parent=styles["Normal"], fontName="Helvetica",
        fontSize=8.5, textColor=MUTED, leading=13,
    ))
    return styles


def _parse_blocks(text: str, citation_numbers: set, styles):
    """Turn the report's Markdown-ish text into a list of reportlab flowables."""
    flowables = []
    lines = text.split("\n")
    i = 0
    bullet_buffer = []

    def flush_bullets():
        if bullet_buffer:
            items = [
                ListItem(Paragraph(_inline_markup(b, citation_numbers), styles["ReportBullet"]))
                for b in bullet_buffer
            ]
            flowables.append(ListFlowable(items, bulletType="bullet", leftIndent=18, spaceAfter=8))
            bullet_buffer.clear()

    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip():
            flush_bullets()
            i += 1
            continue

        if line.startswith("### "):
            flush_bullets()
            flowables.append(Paragraph(_inline_markup(line[4:], citation_numbers), styles["ReportH3"]))
        elif line.startswith("## "):
            flush_bullets()
            flowables.append(Paragraph(_inline_markup(line[3:], citation_numbers), styles["ReportH2"]))
        elif line.startswith("# "):
            flush_bullets()
            flowables.append(Paragraph(_inline_markup(line[2:], citation_numbers), styles["ReportTitle"]))
        elif line.strip() == "---":
            flush_bullets()
            flowables.append(Spacer(1, 10))
        elif re.match(r"^[*\-]\s+", line):
            bullet_buffer.append(re.sub(r"^[*\-]\s+", "", line))
        elif re.match(r"^\d+\.\s+", line):
            bullet_buffer.append(re.sub(r"^\d+\.\s+", "", line))
        else:
            flush_bullets()
            flowables.append(Paragraph(_inline_markup(line, citation_numbers), styles["ReportBody"]))

        i += 1

    flush_bullets()
    return flowables


def generate_pdf(query: str, report_text: str, citations: list) -> bytes:
    """Returns raw PDF bytes for the given report and its citations."""
    styles = _build_styles()
    citation_numbers = {c["n"] for c in citations}

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=LETTER,
        topMargin=0.85 * inch, bottomMargin=0.85 * inch,
        leftMargin=0.9 * inch, rightMargin=0.9 * inch,
        title=query[:100] or "Research Report",
    )

    story = [Paragraph(_xml_escape(query), styles["ReportTitle"]), Spacer(1, 14)]
    story.extend(_parse_blocks(report_text, citation_numbers, styles))

    if citations:
        story.append(Paragraph("SOURCES", styles["SourcesHeading"]))
        for c in citations:
            title = _xml_escape(c["title"])
            url = _xml_escape(c["url"])
            # <a name="srcN"/> is the anchor the inline [n] <link> tags above jump to
            entry = f'<a name="src{c["n"]}"/>{c["n"]}. <link href="{url}" color="#8a5a1e"><u>{title}</u></link>'
            story.append(Paragraph(entry, styles["SourceItem"]))

    doc.build(story)
    return buffer.getvalue()
