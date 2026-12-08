"""End-to-end document processing pipeline: extraction, chunking, indexing, and AI analysis."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from backend.database import DatabaseManager
from backend.information_extractor import extract_information
from backend.semantic_search import SemanticSearchEngine
from backend.summarizer import summarize_and_analyze
from backend.text_extractor import DocumentValidationError, PageContent, extract_text


def chunk_pages(
    pages: list[PageContent],
    chunk_size: int = 750,
    overlap: int = 120,
) -> list[dict[str, Any]]:
    """Split extracted pages into overlapping semantic chunks preserving page & section metadata."""
    chunks: list[dict[str, Any]] = []
    chunk_index = 0
    global_offset = 0

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        # Split into paragraphs/sentences so chunks end cleanly on natural boundaries
        segments = re.split(r"(?<=[.!?])\s+|\n+", text)
        current_buf: list[str] = []
        current_len = 0

        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue

            if current_len + len(seg) + 1 > chunk_size and current_buf:
                chunk_text = " ".join(current_buf).strip()
                chunks.append(
                    {
                        "chunk_index": chunk_index,
                        "page_number": page.page_number,
                        "section_title": page.section_hint,
                        "content": chunk_text,
                        "char_start": global_offset,
                        "char_end": global_offset + len(chunk_text),
                        "token_estimate": max(1, len(chunk_text) // 4),
                    }
                )
                chunk_index += 1
                global_offset += len(chunk_text)

                # Carry trailing sentences for overlap
                overlap_buf: list[str] = []
                overlap_len = 0
                for prev in reversed(current_buf):
                    if overlap_len + len(prev) > overlap:
                        break
                    overlap_buf.insert(0, prev)
                    overlap_len += len(prev) + 1
                current_buf = overlap_buf
                current_len = sum(len(x) + 1 for x in current_buf)

            current_buf.append(seg)
            current_len += len(seg) + 1

        if current_buf:
            chunk_text = " ".join(current_buf).strip()
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "page_number": page.page_number,
                    "section_title": page.section_hint,
                    "content": chunk_text,
                    "char_start": global_offset,
                    "char_end": global_offset + len(chunk_text),
                    "token_estimate": max(1, len(chunk_text) // 4),
                }
            )
            chunk_index += 1
            global_offset += len(chunk_text)

    return chunks


def process_document_pipeline(
    *,
    doc_id: str,
    file_path: Path,
    filename: str,
    file_type: str,
    db: DatabaseManager,
    search_engine: SemanticSearchEngine,
) -> None:
    """Execute extraction, chunking, embedding, summarization, and info extraction."""
    try:
        db.update_document_status(
            doc_id,
            status="extracting",
            progress=20,
            status_message="Extracting and cleaning document text...",
        )
        extraction = extract_text(file_path, file_type)

        db.update_document_status(
            doc_id,
            status="chunking",
            progress=40,
            status_message=f"Splitting {extraction.page_count} page(s) into semantic chunks...",
        )
        chunks = chunk_pages(extraction.pages)

        db.update_document_status(
            doc_id,
            status="embedding",
            progress=60,
            status_message=f"Generating embeddings & building vector index for {len(chunks)} chunks...",
        )
        db.save_chunks(doc_id, chunks)
        search_engine.index_document(doc_id, filename, chunks)

        db.update_document_status(
            doc_id,
            status="analyzing",
            progress=80,
            status_message="Generating AI summaries, key points, and structured entities...",
        )
        summary_bundle, ai_mode = summarize_and_analyze(
            full_text=extraction.full_text,
            pages=[p.to_dict() for p in extraction.pages],
            filename=filename,
            search_engine=search_engine,
        )
        extracted_info = extract_information(
            full_text=extraction.full_text,
            metadata=extraction.metadata,
            filename=filename,
            analysis=summary_bundle["analysis"],
        )

        db.save_document_results(
            doc_id,
            page_count=extraction.page_count,
            word_count=extraction.word_count,
            char_count=extraction.char_count,
            extracted_text=extraction.full_text,
            pages=[p.to_dict() for p in extraction.pages],
            short_summary=summary_bundle["short_summary"],
            detailed_summary=summary_bundle["detailed_summary"],
            analysis=summary_bundle["analysis"],
            extracted_info=extracted_info,
            ai_mode=ai_mode,
            chunk_count=len(chunks),
        )
    except DocumentValidationError as exc:
        db.update_document_status(
            doc_id,
            status="failed",
            progress=0,
            status_message="Document validation failed",
            error_message=str(exc),
        )
    except Exception as exc:
        db.update_document_status(
            doc_id,
            status="failed",
            progress=0,
            status_message="Processing error occurred",
            error_message=f"Failed to process document: {exc}",
        )
