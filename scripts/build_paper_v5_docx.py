#!/usr/bin/env python3
"""Build the data-centric Applied Sciences manuscript from reviewed Markdown."""

from __future__ import annotations

import argparse
import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "BATNet_paper_ApplSci_v4.docx"
DEFAULT_MARKDOWN = ROOT / "reports" / "paper_v5_work" / "content_final.md"
DEFAULT_OUTPUT = ROOT / "SourceBalanced_Drowning_ApplSci_v5.docx"
FIGURES = ROOT / "paper_figures_v5"
SOURCE_SHA256 = "42BEE1A86A52916A99757BFCC4536DB5E0ACAA57BBABEEB626083E3B146464FC"
PLACEHOLDER_RE = re.compile(r"\[LOCKED_[A-Z0-9_]+\]")
TABLE_DIVIDER_RE = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+$")
FIGURE_RE = re.compile(r"^\[FIGURE:\s*([^|\]]+)\|\s*([^\]]+)\]$")
INLINE_RE = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def find_style(doc: Document, name: str, fallback: str = "Normal") -> str:
    return name if name in {style.name for style in doc.styles} else fallback


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width_twips: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_twips))
    tc_w.set(qn("w:type"), "dxa")


def clean_markdown(text: str) -> str:
    return text.replace("\\(", "").replace("\\)", "")


def add_inline(paragraph, text: str, size: float | None = None) -> None:
    cursor = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > cursor:
            run = paragraph.add_run(clean_markdown(text[cursor : match.start()]))
            if size is not None:
                run.font.size = Pt(size)
        token = match.group(0)
        run = paragraph.add_run(clean_markdown(token[2:-2] if token.startswith("**") else token[1:-1]))
        if token.startswith("**"):
            run.bold = True
        else:
            run.font.name = "Consolas"
        if size is not None:
            run.font.size = Pt(size)
        cursor = match.end()
    if cursor < len(text):
        run = paragraph.add_run(clean_markdown(text[cursor:]))
        if size is not None:
            run.font.size = Pt(size)


def normalize_block(lines: list[str]) -> str:
    return " ".join(line.strip() for line in lines).strip()


def split_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def parse_markdown(text: str) -> tuple[str, str, str, list[dict[str, object]]]:
    lines = text.splitlines()
    title = next(line[2:].strip() for line in lines if line.startswith("# "))
    section = "front"
    abstract_lines: list[str] = []
    keywords = ""
    blocks: list[dict[str, object]] = []
    paragraph_lines: list[str] = []
    pending_caption: str | None = None

    def flush_paragraph() -> None:
        nonlocal paragraph_lines, pending_caption
        if not paragraph_lines:
            return
        value = normalize_block(paragraph_lines)
        paragraph_lines = []
        if not value or value.startswith("Status:"):
            return
        if section == "abstract":
            abstract_lines.append(value)
        elif value.startswith("**Keywords:**"):
            pass
        elif value.startswith("**Table ") and value.endswith("**"):
            pending_caption = value[2:-2]
        else:
            blocks.append({"type": "paragraph", "text": value})

    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        if line.startswith("# ") or line.startswith("Status:"):
            index += 1
            continue
        if line.startswith("## "):
            flush_paragraph()
            heading = line[3:].strip()
            if heading == "Abstract":
                section = "abstract"
            else:
                section = "body"
                blocks.append({"type": "h1", "text": heading})
            index += 1
            continue
        if line.startswith("### "):
            flush_paragraph()
            section = "body"
            blocks.append({"type": "h2", "text": line[4:].strip()})
            index += 1
            continue
        if line.startswith("**Keywords:**"):
            flush_paragraph()
            keywords = line.replace("**Keywords:**", "", 1).strip()
            section = "body"
            index += 1
            continue
        figure_match = FIGURE_RE.match(line.strip())
        if figure_match:
            flush_paragraph()
            blocks.append(
                {
                    "type": "figure",
                    "filename": figure_match.group(1).strip(),
                    "caption": figure_match.group(2).strip(),
                }
            )
            index += 1
            continue
        if line.startswith("|") and index + 1 < len(lines) and TABLE_DIVIDER_RE.match(lines[index + 1].strip()):
            flush_paragraph()
            headers = split_table_row(line)
            rows = []
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_table_row(lines[index]))
                index += 1
            blocks.append(
                {
                    "type": "table",
                    "caption": pending_caption or "",
                    "headers": headers,
                    "rows": rows,
                }
            )
            pending_caption = None
            continue
        if not line.strip():
            flush_paragraph()
        else:
            paragraph_lines.append(line)
        index += 1
    flush_paragraph()
    if not title or not abstract_lines or not keywords:
        raise RuntimeError("title, abstract, or keywords missing from Markdown")
    return title, " ".join(abstract_lines), keywords, blocks


def set_cell_text(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.CENTER) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    add_inline(paragraph, text, 8.0)
    if bold:
        for run in paragraph.runs:
            run.bold = True
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_update_fields(doc: Document) -> None:
    settings = doc.settings._element
    element = settings.find(qn("w:updateFields"))
    if element is None:
        element = OxmlElement("w:updateFields")
        settings.append(element)
    element.set(qn("w:val"), "true")


def build(markdown: Path, output: Path, allow_placeholders: bool) -> None:
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("Applied Sciences reference changed; refusing silent template drift")
    raw = markdown.read_text(encoding="utf-8")
    placeholders = sorted(set(PLACEHOLDER_RE.findall(raw)))
    if placeholders and not allow_placeholders:
        raise RuntimeError(f"unresolved locked-result placeholders: {placeholders}")
    title, abstract, keywords, blocks = parse_markdown(raw)
    doc = Document(SOURCE)
    table_style = doc.tables[0].style.name if doc.tables else "Table Grid"
    style_title = find_style(doc, "MDPI_1.2_title")
    style_abstract = find_style(doc, "MDPI_1.7_abstract")
    style_keywords = find_style(doc, "MDPI_1.8_keywords")
    style_h1 = find_style(doc, "MDPI_2.1_heading1", "Heading 1")
    style_h2 = find_style(doc, "MDPI_2.2_heading2", "Heading 2")
    style_body = find_style(doc, "MDPI_3.1_text")
    style_table_caption = find_style(doc, "MDPI_4.1_table_caption", style_body)
    style_figure_caption = find_style(doc, "MDPI_5.1_figure_caption", style_body)

    title_paragraph = next(p for p in doc.paragraphs if p.style.name == style_title)
    title_paragraph.text = title
    abstract_paragraphs = [p for p in doc.paragraphs if p.style.name == style_abstract]
    abstract_text_paragraph = next(p for p in abstract_paragraphs if p.text.strip() != "Abstract")
    abstract_text_paragraph.text = abstract
    keywords_paragraph = next(p for p in doc.paragraphs if p.style.name == style_keywords)
    keywords_paragraph.text = f"Keywords: {keywords}"

    body = doc._body._element
    children = list(body)
    keyword_index = children.index(keywords_paragraph._p)
    for element in children[keyword_index + 1 :]:
        if element.tag != qn("w:sectPr"):
            body.remove(element)

    def add_paragraph(text: str, style: str, keep: bool = False, align=None):
        paragraph = doc.add_paragraph(style=style)
        add_inline(paragraph, text)
        paragraph.paragraph_format.keep_with_next = keep
        paragraph.paragraph_format.widow_control = True
        if align is not None:
            paragraph.alignment = align
        return paragraph

    def add_table(block: dict[str, object]) -> None:
        caption = str(block["caption"])
        if caption:
            add_paragraph(caption, style_table_caption, keep=True)
        headers = list(block["headers"])
        rows = list(block["rows"])
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = table_style
        table.autofit = False
        total_twips = 10466
        widths = [total_twips // len(headers)] * len(headers)
        widths[-1] += total_twips - sum(widths)
        for column, header in enumerate(headers):
            set_cell_text(table.rows[0].cells[column], str(header), bold=True)
            shade_cell(table.rows[0].cells[column], "D9EAF7")
        set_repeat_table_header(table.rows[0])
        for row_values in rows:
            if len(row_values) != len(headers):
                raise RuntimeError(f"table width mismatch: {row_values}")
            row = table.add_row()
            prevent_row_split(row)
            for column, value in enumerate(row_values):
                alignment = WD_ALIGN_PARAGRAPH.LEFT if column == 0 else WD_ALIGN_PARAGRAPH.CENTER
                set_cell_text(row.cells[column], str(value), align=alignment)
        for row in table.rows:
            for column, width in enumerate(widths):
                set_cell_width(row.cells[column], width)
        doc.add_paragraph(style=style_body)

    def add_figure(block: dict[str, object]) -> None:
        path = FIGURES / str(block["filename"])
        if not path.is_file():
            if not allow_placeholders:
                raise FileNotFoundError(path)
            pending = add_paragraph(
                f'[Figure pending locked results: {block["filename"]}]',
                style_body,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
            pending.paragraph_format.keep_with_next = True
            add_paragraph(
                str(block["caption"]),
                style_figure_caption,
                align=WD_ALIGN_PARAGRAPH.CENTER,
            )
            return
        section = doc.sections[0]
        usable = section.page_width - section.left_margin - section.right_margin
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(str(path), width=min(usable, Inches(6.35)))
        add_paragraph(
            str(block["caption"]),
            style_figure_caption,
            align=WD_ALIGN_PARAGRAPH.CENTER,
        )

    for block in blocks:
        kind = block["type"]
        if kind == "h1":
            add_paragraph(str(block["text"]), style_h1, keep=True)
        elif kind == "h2":
            add_paragraph(str(block["text"]), style_h2, keep=True)
        elif kind == "paragraph":
            text = str(block["text"])
            if text in ("\\[", "\\]"):
                continue
            equation = text.startswith("\\[") and text.endswith("\\]")
            if equation:
                text = text[2:-2].strip()
            add_paragraph(
                text,
                style_body,
                align=WD_ALIGN_PARAGRAPH.CENTER if equation or text.startswith("\\theta") else None,
            )
        elif kind == "table":
            add_table(block)
        elif kind == "figure":
            add_figure(block)
        else:
            raise RuntimeError(f"unsupported block: {kind}")

    set_update_fields(doc)
    doc.core_properties.title = title
    doc.core_properties.subject = "Auditable cross-domain drowning-state detection"
    doc.core_properties.keywords = keywords
    doc.core_properties.modified = datetime.now(timezone.utc)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    if sha256(SOURCE) != SOURCE_SHA256:
        raise RuntimeError("reference changed during authoring")
    print(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--allow-placeholders", action="store_true")
    args = parser.parse_args()
    build(args.markdown.resolve(), args.output.resolve(), args.allow_placeholders)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
