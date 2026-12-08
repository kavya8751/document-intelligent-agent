"""SQLite persistence layer for the Document Intelligence Agent."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Thread-safe SQLite database manager for documents, chunks, and chat history."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    page_count INTEGER DEFAULT 0,
                    word_count INTEGER DEFAULT 0,
                    char_count INTEGER DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress INTEGER NOT NULL DEFAULT 0,
                    status_message TEXT DEFAULT 'Queued for processing',
                    error_message TEXT DEFAULT '',
                    extracted_text TEXT DEFAULT '',
                    pages_json TEXT DEFAULT '[]',
                    short_summary TEXT DEFAULT '',
                    detailed_summary TEXT DEFAULT '',
                    analysis_json TEXT DEFAULT '{}',
                    extracted_info_json TEXT DEFAULT '{}',
                    ai_mode TEXT DEFAULT 'local',
                    chunk_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER NOT NULL DEFAULT 1,
                    section_title TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    char_start INTEGER DEFAULT 0,
                    char_end INTEGER DEFAULT 0,
                    token_estimate INTEGER DEFAULT 0,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id
                    ON document_chunks(document_id, chunk_index);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chat_doc_id
                    ON chat_messages(document_id, id);
                """
            )

    def create_document(
        self,
        *,
        doc_id: str,
        filename: str,
        stored_filename: str,
        file_type: str,
        mime_type: str,
        file_size: int,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, filename, stored_filename, file_type, mime_type, file_size,
                    status, progress, status_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'queued', 5, 'Uploaded and queued for processing', ?, ?)
                """,
                (doc_id, filename, stored_filename, file_type, mime_type, file_size, now, now),
            )
        return self.get_document(doc_id)  # type: ignore[return-value]

    def update_document_status(
        self,
        doc_id: str,
        *,
        status: str,
        progress: int,
        status_message: str,
        error_message: str = "",
    ) -> None:
        now = _utc_now()
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = ?, progress = ?, status_message = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (status, progress, status_message, error_message, now, doc_id),
            )

    def save_document_results(
        self,
        doc_id: str,
        *,
        page_count: int,
        word_count: int,
        char_count: int,
        extracted_text: str,
        pages: list[dict[str, Any]],
        short_summary: str,
        detailed_summary: str,
        analysis: dict[str, Any],
        extracted_info: dict[str, Any],
        ai_mode: str,
        chunk_count: int,
    ) -> None:
        now = _utc_now()
        with self._lock, self._connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET page_count = ?,
                    word_count = ?,
                    char_count = ?,
                    extracted_text = ?,
                    pages_json = ?,
                    short_summary = ?,
                    detailed_summary = ?,
                    analysis_json = ?,
                    extracted_info_json = ?,
                    ai_mode = ?,
                    chunk_count = ?,
                    status = 'completed',
                    progress = 100,
                    status_message = 'Analysis complete',
                    error_message = '',
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    page_count,
                    word_count,
                    char_count,
                    extracted_text,
                    json.dumps(pages),
                    short_summary,
                    detailed_summary,
                    json.dumps(analysis),
                    json.dumps(extracted_info),
                    ai_mode,
                    chunk_count,
                    now,
                    doc_id,
                ),
            )

    def save_chunks(self, doc_id: str, chunks: list[dict[str, Any]]) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM document_chunks WHERE document_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO document_chunks (
                    document_id, chunk_index, page_number, section_title,
                    content, char_start, char_end, token_estimate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        c["chunk_index"],
                        c.get("page_number", 1),
                        c.get("section_title", ""),
                        c["content"],
                        c.get("char_start", 0),
                        c.get("char_end", 0),
                        c.get("token_estimate", max(1, len(c["content"]) // 4)),
                    )
                    for c in chunks
                ],
            )

    def get_chunks_by_document(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT chunk_index, page_number, section_title, content, char_start, char_end, token_estimate
                FROM document_chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                """,
                (doc_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def _hydrate_document(self, row: sqlite3.Row, include_text: bool = True) -> dict[str, Any]:
        doc = dict(row)
        doc["pages"] = json.loads(doc.pop("pages_json") or "[]")
        doc["analysis"] = json.loads(doc.pop("analysis_json") or "{}")
        doc["extracted_info"] = json.loads(doc.pop("extracted_info_json") or "{}")
        if not include_text:
            doc.pop("extracted_text", None)
            doc.pop("pages", None)
        return doc

    def get_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._hydrate_document(row, include_text=True) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, filename, stored_filename, file_type, mime_type, file_size,
                       page_count, word_count, char_count, status, progress, status_message,
                       error_message, short_summary, ai_mode, chunk_count, created_at, updated_at,
                       '[]' AS pages_json, '{}' AS analysis_json, '{}' AS extracted_info_json
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [self._hydrate_document(row, include_text=False) for row in rows]

    def delete_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        doc = self.get_document(doc_id)
        if not doc:
            return None
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return doc

    def add_chat_message(
        self,
        doc_id: str,
        role: str,
        content: str,
        sources: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        sources_json = json.dumps(sources or [])
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chat_messages (document_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (doc_id, role, content, sources_json, now),
            )
            msg_id = cursor.lastrowid
        return {
            "id": msg_id,
            "document_id": doc_id,
            "role": role,
            "content": content,
            "sources": sources or [],
            "created_at": now,
        }

    def get_chat_history(self, doc_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, document_id, role, content, sources_json, created_at
                FROM chat_messages
                WHERE document_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (doc_id, limit),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["sources"] = json.loads(item.pop("sources_json") or "[]")
            result.append(item)
        return result

    def clear_chat_history(self, doc_id: str) -> None:
        with self._lock, self._connection() as conn:
            conn.execute("DELETE FROM chat_messages WHERE document_id = ?", (doc_id,))
