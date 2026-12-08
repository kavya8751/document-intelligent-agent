"""Document validation and multi-format text extraction (PDF, DOCX, TXT)."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docx
from PyPDF2 import PdfReader

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:  # pragma: no cover - fallback handled gracefully
    fitz = None


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}

ALLOWED_MIME_TYPES = {
    ".pdf": {"application/pdf", "application/x-pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
        "application/octet-stream",
    },
    ".txt": {"text/plain", "text/markdown", "application/octet-stream"},
}


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails security or format validation."""


@dataclass
class PageContent:
    page_number: int
    text: str
    section_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "text": self.text,
            "section_hint": self.section_hint,
        }


@dataclass
class ExtractionResult:
    pages: list[PageContent]
    full_text: str
    page_count: int
    word_count: int
    char_count: int
    metadata: dict[str, str] = field(default_factory=dict)


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace, fix broken hyphenations, and remove control chars."""
    if not text:
        return ""
    # Remove null bytes and non-printable control chars (keep \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated words split across PDF line breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse tabs and excessive spaces on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse >2 consecutive blank lines to 1 blank line
    cleaned_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def detect_section_hint(text: str) -> str:
    """Heuristically identify a prominent heading or first meaningful line."""
    for line in text.splitlines():
        candidate = line.strip()
        if 3 <= len(candidate) <= 90 and not candidate.endswith("."):
            return candidate
    return ""


def validate_file_content(file_path: Path, extension: str, declared_mime: str = "") -> str:
    """Verify file magic bytes and structure to prevent spoofed or malicious uploads."""
    ext = extension.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            f"Unsupported file type '{ext}'. Allowed formats: PDF, DOCX, TXT."
        )

    if not file_path.exists() or file_path.stat().st_size == 0:
        raise DocumentValidationError("Uploaded file is empty.")

    with file_path.open("rb") as f:
        header = f.read(4096)

    if ext == ".pdf":
        if not header.lstrip().startswith(b"%PDF"):
            raise DocumentValidationError(
                "Invalid PDF file: file signature does not match a valid PDF document."
            )
        return "application/pdf"

    if ext == ".docx":
        if not header.startswith(b"PK\x03\x04"):
            raise DocumentValidationError(
                "Invalid DOCX file: file signature does not match an Office Open XML archive."
            )
        try:
            with zipfile.ZipFile(file_path, "r") as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise DocumentValidationError(
                        "Invalid DOCX structure: missing word/document.xml."
                    )
                # Guard against zip bombs (extreme uncompressed ratio)
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                compressed_size = max(1, file_path.stat().st_size)
                if total_uncompressed > 200 * 1024 * 1024 or (
                    total_uncompressed / compressed_size > 120 and total_uncompressed > 10 * 1024 * 1024
                ):
                    raise DocumentValidationError(
                        "Rejected DOCX file due to unsafe compression ratio."
                    )
        except zipfile.BadZipFile as exc:
            raise DocumentValidationError("Corrupted DOCX archive.") from exc
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    # TXT validation: ensure no null bytes (binary executable protection) and valid text decoding
    if b"\x00" in header:
        raise DocumentValidationError(
            "Invalid TXT file: binary content detected."
        )
    if declared_mime and declared_mime not in ALLOWED_MIME_TYPES[".txt"] and not declared_mime.startswith("text/"):
        raise DocumentValidationError(
            f"Unexpected MIME type '{declared_mime}' for TXT file."
        )
    return "text/plain"


def _extract_pdf(file_path: Path) -> tuple[list[PageContent], dict[str, str]]:
    pages: list[PageContent] = []
    metadata: dict[str, str] = {}

    if fitz is not None:
        try:
            with fitz.open(str(file_path)) as doc:
                raw_meta = doc.metadata or {}
                for key in ("title", "author", "creationDate", "modDate", "subject"):
                    val = (raw_meta.get(key) or "").strip()
                    if val:
                        metadata[key] = val
                for idx, page in enumerate(doc, start=1):
                    raw_text = page.get_text("text") or ""
                    cleaned = clean_extracted_text(raw_text)
                    if cleaned:
                        pages.append(
                            PageContent(
                                page_number=idx,
                                text=cleaned,
                                section_hint=detect_section_hint(cleaned),
                            )
                        )
            if pages:
                return pages, metadata
        except Exception:
            # Fall back to PyPDF2 below if PyMuPDF hits an edge case
            pages = []

    reader = PdfReader(str(file_path))
    if reader.metadata:
        for attr, key in [("/Title", "title"), ("/Author", "author"), ("/CreationDate", "creationDate")]:
            val = reader.metadata.get(attr)
            if isinstance(val, str) and val.strip():
                metadata[key] = val.strip()

    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_extracted_text(raw_text)
        if cleaned:
            pages.append(
                PageContent(
                    page_number=idx,
                    text=cleaned,
                    section_hint=detect_section_hint(cleaned),
                )
            )
    return pages, metadata


def _extract_docx(file_path: Path) -> tuple[list[PageContent], dict[str, str]]:
    document = docx.Document(str(file_path))
    metadata: dict[str, str] = {}
    props = document.core_properties
    if props.title:
        metadata["title"] = props.title.strip()
    if props.author:
        metadata["author"] = props.author.strip()
    if props.created:
        metadata["creationDate"] = props.created.strftime("%Y-%m-%d")

    blocks: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name:
            blocks.append(f"\n{text}")
        else:
            blocks.append(text)

    for table in document.tables:
        table_rows: list[str] = []
        for row in table.rows:
            cells = [clean_extracted_text(cell.text).replace("\n", " ") for cell in row.cells]
            if any(cells):
                table_rows.append(" | ".join(cells))
        if table_rows:
            blocks.append("\n".join(table_rows))

    full_cleaned = clean_extracted_text("\n".join(blocks))
    if not full_cleaned:
        return [], metadata

    # Group DOCX content into logical ~2,200-character sections/pages for citation clarity
    pages: list[PageContent] = []
    paragraphs = [p for p in full_cleaned.split("\n") if p.strip()]
    buffer: list[str] = []
    buf_len = 0
    page_num = 1
    for p in paragraphs:
        buffer.append(p)
        buf_len += len(p) + 1
        if buf_len >= 2200:
            joined = "\n".join(buffer)
            pages.append(
                PageContent(
                    page_number=page_num,
                    text=joined,
                    section_hint=detect_section_hint(joined),
                )
            )
            page_num += 1
            buffer = []
            buf_len = 0
    if buffer:
        joined = "\n".join(buffer)
        pages.append(
            PageContent(
                page_number=page_num,
                text=joined,
                section_hint=detect_section_hint(joined),
            )
        )
    return pages, metadata


def _extract_txt(file_path: Path) -> tuple[list[PageContent], dict[str, str]]:
    raw_bytes = file_path.read_bytes()
    decoded = ""
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        decoded = raw_bytes.decode("utf-8", errors="replace")

    cleaned = clean_extracted_text(decoded)
    if not cleaned:
        return [], {}

    # Split large text documents into logical sections (~2,500 chars each)
    pages: list[PageContent] = []
    lines = cleaned.split("\n")
    buffer: list[str] = []
    buf_len = 0
    page_num = 1
    for line in lines:
        buffer.append(line)
        buf_len += len(line) + 1
        if buf_len >= 2500 and not line.strip():
            joined = clean_extracted_text("\n".join(buffer))
            if joined:
                pages.append(
                    PageContent(
                        page_number=page_num,
                        text=joined,
                        section_hint=detect_section_hint(joined),
                    )
                )
                page_num += 1
            buffer = []
            buf_len = 0
    if buffer:
        joined = clean_extracted_text("\n".join(buffer))
        if joined:
            pages.append(
                PageContent(
                    page_number=page_num,
                    text=joined,
                    section_hint=detect_section_hint(joined),
                )
            )
    return pages, {}


def extract_text(file_path: str | Path, file_type: str) -> ExtractionResult:
    """Extract and clean text from PDF, DOCX, or TXT files."""
    path = Path(file_path)
    ext = file_type.lower()
    if not ext.startswith("."):
        ext = f".{ext}"

    if ext == ".pdf":
        pages, metadata = _extract_pdf(path)
    elif ext == ".docx":
        pages, metadata = _extract_docx(path)
    elif ext == ".txt":
        pages, metadata = _extract_txt(path)
    else:
        raise DocumentValidationError(f"Unsupported file extension: {ext}")

    if not pages:
        raise DocumentValidationError(
            "No readable text could be extracted from this document. "
            "If this is a scanned image-only PDF, please run OCR first."
        )

    full_text = "\n\n".join(page.text for page in pages).strip()
    words = re.findall(r"\b\w+\b", full_text)
    return ExtractionResult(
        pages=pages,
        full_text=full_text,
        page_count=len(pages),
        word_count=len(words),
        char_count=len(full_text),
        metadata=metadata,
    )
