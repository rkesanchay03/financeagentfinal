"""Table-aware PDF & TXT ingestion pipeline using PyMuPDF + pdfplumber."""

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import fitz
import pdfplumber

logger = logging.getLogger("finsight.ingestion")

_SECTION_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Financial Highlights", ("financial highlights", "key performance indicators", "10-year financial", "at a glance")),
    ("Statement of Profit and Loss", ("statement of profit and loss", "income statement", "operating expenses")),
    ("Balance Sheet & Equity", ("balance sheet", "changes in equity", "shareholders' equity", "capital adequacy")),
    ("Cash Flows", ("cash flow", "operating activities", "investing activities")),
    ("Segment Performance", ("segment", "business overview", "digital services", "wholesale banking", "retail")),
    ("Risk and Governance", ("risk management", "enterprise risk", "corporate governance", "board of directors", "executive committee")),
    ("ESG and Sustainability", ("esg", "brsr", "sustainability", "natural capital", "emissions", "scope 3", "energy efficiency")),
    ("Subsidiaries", ("subsidiary", "aoc-1", "name of the subsidiary")),
]

_KNOWN_FILENAME_META: dict[str, tuple[str, str]] = {
    "RIL_AR_2025.pdf": ("Reliance Industries", "FY25"),
    "AIRTEL_AR_2025.pdf": ("Bharti Airtel", "FY25"),
    "HDFCBANK_AR_2025.pdf": ("HDFC Bank", "FY25"),
    "INFY_AR_2026.pdf": ("Infosys", "FY26"),
}


@dataclass
class ChunkRecord:
    doc_filename: str
    company: str
    fiscal_year: str
    section: str
    page_number: int
    chunk_index: int
    chunk_type: str  # "text" | "table"
    chunk_text: str


def clean_extracted_text(text: str) -> str:
    """Normalize Unicode ligatures (e.g. fi/fl), line-break hyphens, and spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*", "-", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def infer_document_metadata(doc_filename: str, company: str = "", fiscal_year: str = "") -> tuple[str, str]:
    """Infer company and fiscal year from filename if not explicitly provided."""
    base = Path(doc_filename).name
    inferred_company, inferred_year = _KNOWN_FILENAME_META.get(base, ("", ""))
    return (company or inferred_company or base.rsplit(".", 1)[0], fiscal_year or inferred_year or "Unknown")


def detect_section(page_text: str) -> str:
    """Classify the primary annual-report section of a page via heading rules."""
    lower = page_text.lower()
    for section_name, keywords in _SECTION_RULES:
        if any(kw in lower for kw in keywords):
            return section_name
    return "General"


def _rows_to_markdown_table(rows: list[list[Optional[str]]]) -> str:
    """Convert raw extracted table cells into a clean, header-preserved Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [
            re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(c or ""))).strip().replace("|", "/")
            for c in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols < 2:
        return ""

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _looks_tabular(page: fitz.Page, raw_text: str) -> bool:
    """Fast heuristic to skip expensive vector-drawing table detection on prose/infographic pages."""
    num_tokens = len(re.findall(r"\b\d[\d,.]*\b", raw_text))
    if num_tokens < 10:
        return False
    if len(page.get_drawings()) > 450:
        return False
    lines_with_nums = sum(1 for ln in raw_text.splitlines() if len(re.findall(r"\d", ln)) >= 3)
    return lines_with_nums >= 5


def extract_tables_from_fitz_page(page: fitz.Page, raw_text: str = "") -> list[str]:
    """Extract tables via PyMuPDF's C-backed detector on pages with tabular cues."""
    if raw_text and not _looks_tabular(page, raw_text):
        return []
    tables_md: list[str] = []
    try:
        finder = page.find_tables()
        for tbl in getattr(finder, "tables", []):
            rows = tbl.extract()
            md = _rows_to_markdown_table(rows)
            if md and len(md) >= 40:
                tables_md.append(md)
    except Exception as exc:
        logger.debug("fitz table extraction skipped on page %s: %s", page.number + 1, exc)
    return tables_md


def extract_tables_with_pdfplumber(pdf_bytes_or_path, page_indices_zero_based: list[int]) -> dict[int, list[str]]:
    """Fallback/high-precision pdfplumber table extraction for targeted pages."""
    results: dict[int, list[str]] = {}
    with pdfplumber.open(pdf_bytes_or_path) as pdf:
        for idx in page_indices_zero_based:
            if 0 <= idx < len(pdf.pages):
                md_list = []
                for raw_tbl in pdf.pages[idx].extract_tables() or []:
                    md = _rows_to_markdown_table(raw_tbl)
                    if md and len(md) >= 40:
                        md_list.append(md)
                if md_list:
                    results[idx] = md_list
    return results


def chunk_page_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split a single page's prose into boundary-aware overlapping chunks."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            boundary = -1
            for sep in (". ", "? ", "! ", "\n", " "):
                idx = text.rfind(sep, start, end)
                if idx > start + (chunk_size // 2):
                    boundary = idx + len(sep)
                    break
            if boundary != -1:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= text_len:
            break
        start = end - chunk_overlap
    return chunks


def _split_large_table_markdown(table_md: str, max_chars: int = 1800) -> list[str]:
    """Split oversized Markdown tables by rows while repeating header rows in every chunk."""
    if len(table_md) <= max_chars:
        return [table_md]

    lines = table_md.splitlines()
    if len(lines) <= 3:
        return [table_md]

    header_block = lines[:2]
    chunks: list[str] = []
    current = list(header_block)
    current_len = sum(len(l) + 1 for l in current)

    for row_line in lines[2:]:
        if current_len + len(row_line) + 1 > max_chars and len(current) > 2:
            chunks.append("\n".join(current))
            current = list(header_block)
            current_len = sum(len(l) + 1 for l in current)
        current.append(row_line)
        current_len += len(row_line) + 1

    if len(current) > 2:
        chunks.append("\n".join(current))
    return chunks


def parse_pdf_to_chunks(
    source: str | bytes,
    doc_filename: str,
    company: str = "",
    fiscal_year: str = "",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    extract_tables: bool = True,
) -> tuple[list[ChunkRecord], int]:
    """
    Parse a PDF into metadata-tagged prose + Markdown table chunks.
    Returns (chunk_records, pages_parsed).
    """
    comp, fy = infer_document_metadata(doc_filename, company, fiscal_year)
    if isinstance(source, (bytes, bytearray)):
        doc = fitz.open(stream=source, filetype="pdf")
    else:
        doc = fitz.open(source)

    records: list[ChunkRecord] = []
    chunk_idx = 0
    pages_parsed = len(doc)

    for page_i in range(pages_parsed):
        page = doc[page_i]
        page_num = page_i + 1
        raw_text = clean_extracted_text(page.get_text("text") or "")
        if not raw_text:
            continue

        section = detect_section(raw_text)

        for piece in chunk_page_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            records.append(
                ChunkRecord(
                    doc_filename=doc_filename,
                    company=comp,
                    fiscal_year=fy,
                    section=section,
                    page_number=page_num,
                    chunk_index=chunk_idx,
                    chunk_type="text",
                    chunk_text=piece,
                )
            )
            chunk_idx += 1

        if extract_tables:
            for table_md in extract_tables_from_fitz_page(page, raw_text=raw_text):
                for table_chunk in _split_large_table_markdown(table_md):
                    contextualized = (
                        f"[Table | {comp} {fy} | {section} | Page {page_num}]\n{table_chunk}"
                    )
                    records.append(
                        ChunkRecord(
                            doc_filename=doc_filename,
                            company=comp,
                            fiscal_year=fy,
                            section=section,
                            page_number=page_num,
                            chunk_index=chunk_idx,
                            chunk_type="table",
                            chunk_text=contextualized,
                        )
                    )
                    chunk_idx += 1

    doc.close()
    return records, pages_parsed


def parse_txt_to_chunks(
    text: str,
    doc_filename: str,
    company: str = "",
    fiscal_year: str = "",
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> tuple[list[ChunkRecord], int]:
    """Parse plain text files into metadata-tagged ChunkRecords."""
    comp, fy = infer_document_metadata(doc_filename, company, fiscal_year)
    cleaned = clean_extracted_text(text)
    section = detect_section(cleaned)
    pieces = chunk_page_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    records = [
        ChunkRecord(
            doc_filename=doc_filename,
            company=comp,
            fiscal_year=fy,
            section=section,
            page_number=1,
            chunk_index=idx,
            chunk_type="text",
            chunk_text=piece,
        )
        for idx, piece in enumerate(pieces)
    ]
    return records, 1
