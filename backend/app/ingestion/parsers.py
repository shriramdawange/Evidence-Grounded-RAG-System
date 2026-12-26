"""Format-specific text extraction. Returns blocks that carry page / section metadata."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from app.errors import AppError


@dataclass
class ParsedBlock:
    text: str
    page_number: int | None = None
    section_title: str | None = None


@dataclass
class ParsedDocument:
    blocks: list[ParsedBlock]
    page_count: int | None


def parse_document(ext: str, data: bytes) -> ParsedDocument:
    if ext == "pdf":
        return _parse_pdf(data)
    if ext == "docx":
        return _parse_docx(data)
    if ext == "md":
        return _parse_markdown(data.decode("utf-8"))
    if ext == "txt":
        return ParsedDocument([ParsedBlock(data.decode("utf-8"))], None)
    raise AppError(f"No parser for .{ext}", 415)


def _parse_pdf(data: bytes) -> ParsedDocument:
    import pymupdf  # PyMuPDF

    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # corrupt file
        raise AppError("The PDF could not be opened.", 422) from exc
    if pdf.needs_pass:
        raise AppError("Password-protected PDFs are not supported.", 422)
    blocks = [ParsedBlock(page.get_text("text"), page_number=i + 1) for i, page in enumerate(pdf)]
    count = pdf.page_count
    pdf.close()
    return ParsedDocument(blocks, count)


def _parse_docx(data: bytes) -> ParsedDocument:
    import docx  # python-docx

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise AppError("The DOCX file could not be read.", 422) from exc

    blocks: list[ParsedBlock] = []
    current = ParsedBlock("", None, None)

    def flush_and_start(heading: str | None) -> None:
        nonlocal current
        if current.text.strip():
            blocks.append(current)
        current = ParsedBlock(heading + "\n" if heading else "", None, heading)

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "") if para.style is not None else ""
        if style.startswith("Heading") or style == "Title":
            flush_and_start(text)
        else:
            current.text += text + "\n"
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            current.text += " | ".join(cells) + "\n"
    if current.text.strip():
        blocks.append(current)
    return ParsedDocument(blocks, None)


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _parse_markdown(text: str) -> ParsedDocument:
    blocks: list[ParsedBlock] = []
    section: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            if "".join(buf).strip():
                blocks.append(ParsedBlock("\n".join(buf), None, section))
            section = m.group(2).strip()
            buf = [line]
        else:
            buf.append(line)
    if "".join(buf).strip():
        blocks.append(ParsedBlock("\n".join(buf), None, section))
    return ParsedDocument(blocks, None)
