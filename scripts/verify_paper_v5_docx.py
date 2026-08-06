#!/usr/bin/env python3
"""Structural and package-fidelity verification for the final v5 DOCX."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "BATNet_paper_ApplSci_v4.docx"
DEFAULT_INPUT = ROOT / "SourceBalanced_Drowning_ApplSci_v5.docx"
DEFAULT_OUTPUT = ROOT / "reports" / "paper_v5_work" / "final_structural_audit.json"
SOURCE_SHA256 = "42BEE1A86A52916A99757BFCC4536DB5E0ACAA57BBABEEB626083E3B146464FC"
LOCKED_RE = re.compile(r"\[LOCKED_[A-Z0-9_]+\]")
PRESERVE_PARTS = (
    "word/styles.xml",
    "word/theme/theme1.xml",
    "word/numbering.xml",
    "word/fontTable.xml",
    "word/header1.xml",
    "word/header2.xml",
    "word/header3.xml",
    "word/footer1.xml",
    "word/footer2.xml",
)
REQUIRED_H1 = (
    "1. Introduction",
    "2. Related Work",
    "3. Materials and Methods",
    "4. Results",
    "5. Discussion",
    "6. Limitations and Ethical Considerations",
    "7. Conclusions",
    "Data Availability",
    "Reproducibility Statement",
    "References",
)


def digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def digest(path: Path) -> str:
    return digest_bytes(path.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    path = args.input.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    doc = Document(path)
    all_text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    for table in doc.tables:
        all_text += "\n" + "\n".join(cell.text for row in table.rows for cell in row.cells)
    headings = [
        paragraph.text.strip()
        for paragraph in doc.paragraphs
        if paragraph.style.name == "MDPI_2.1_heading1"
    ]
    sections = []
    for section in doc.sections:
        sections.append(
            {
                "page_width_in": section.page_width.inches,
                "page_height_in": section.page_height.inches,
                "left_margin_in": section.left_margin.inches,
                "right_margin_in": section.right_margin.inches,
                "top_margin_in": section.top_margin.inches,
                "bottom_margin_in": section.bottom_margin.inches,
                "different_first_page_header_footer": section.different_first_page_header_footer,
            }
        )
    with ZipFile(SOURCE) as source_zip, ZipFile(path) as output_zip:
        part_checks = {}
        for name in PRESERVE_PARTS:
            part_checks[name] = {
                "present": name in source_zip.namelist() and name in output_zip.namelist(),
                "identical": (
                    name in source_zip.namelist()
                    and name in output_zip.namelist()
                    and digest_bytes(source_zip.read(name)) == digest_bytes(output_zip.read(name))
                ),
            }
        update_fields = "updateFields" in output_zip.read("word/settings.xml").decode(
            "utf-8", errors="replace"
        )
    locked_tokens = sorted(set(LOCKED_RE.findall(all_text)))
    pending_markers = sorted(
        line for line in all_text.splitlines() if "pending locked results" in line.lower()
    )
    generic_headings = [
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.style.name.startswith("Heading ")
    ]
    issues = []
    if digest(SOURCE) != SOURCE_SHA256:
        issues.append("reference_hash_changed")
    if locked_tokens:
        issues.append("locked_placeholders_present")
    if pending_markers:
        issues.append("pending_figure_markers_present")
    if tuple(headings) != REQUIRED_H1:
        issues.append("required_heading_sequence_mismatch")
    if generic_headings:
        issues.append("generic_heading_styles_present")
    if len(doc.sections) != 1:
        issues.append("section_count_not_one")
    if len(doc.inline_shapes) != 6:
        issues.append("figure_count_not_six")
    if len(doc.tables) != 4:
        issues.append("table_count_not_four")
    if not update_fields:
        issues.append("update_fields_missing")
    if not all(value["identical"] for value in part_checks.values()):
        issues.append("preserve_part_changed_or_missing")
    if sections:
        section = sections[0]
        for name, expected in (
            ("page_width_in", 8.27),
            ("page_height_in", 11.69),
            ("left_margin_in", 0.5),
            ("right_margin_in", 0.5),
        ):
            if abs(section[name] - expected) > 0.03:
                issues.append(f"{name}_mismatch")
    payload = {
        "status": "PASS" if not issues else "FAIL",
        "input": str(path),
        "sha256": digest(path),
        "size_bytes": path.stat().st_size,
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "figures": len(doc.inline_shapes),
        "sections": sections,
        "heading1_sequence": headings,
        "locked_tokens": locked_tokens,
        "pending_markers": pending_markers,
        "generic_headings": generic_headings,
        "update_fields": update_fields,
        "preserve_parts": part_checks,
        "issues": issues,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())

