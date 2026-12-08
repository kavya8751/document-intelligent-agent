"""FastAPI entry point for the Intelligent Document Intelligence Agent."""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

from backend.chatbot import answer_question  # noqa: E402
from backend.database import DatabaseManager  # noqa: E402
from backend.document_processor import process_document_pipeline  # noqa: E402
from backend.llm_client import llm_client  # noqa: E402
from backend.semantic_search import SemanticSearchEngine  # noqa: E402
from backend.text_extractor import (  # noqa: E402
    ALLOWED_EXTENSIONS,
    DocumentValidationError,
    validate_file_content,
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = (BASE_DIR / os.getenv("UPLOAD_DIR", "uploads")).resolve()
VECTOR_STORE_DIR = (BASE_DIR / os.getenv("VECTOR_STORE_DIR", "vector_store")).resolve()
DB_PATH = (BASE_DIR / os.getenv("DATABASE_PATH", "document_intelligence.db")).resolve()
FRONTEND_DIR = (BASE_DIR / "frontend").resolve()
MAX_FILE_SIZE_MB = max(1, int(os.getenv("MAX_FILE_SIZE_MB", "25")))
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

db = DatabaseManager(DB_PATH)
search_engine = SemanticSearchEngine(
    vector_store_dir=VECTOR_STORE_DIR,
    model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
)

app = FastAPI(
    title="Intelligent Document Intelligence Agent",
    description="AI-powered document extraction, summarization, analysis, semantic search, and Q&A.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next: Any) -> Any:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _validate_doc_id(doc_id: str) -> str:
    if not UUID_PATTERN.match(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document ID format.")
    return doc_id


def _sanitize_filename(raw_name: Optional[str]) -> str:
    name = Path(raw_name or "document.txt").name
    name = re.sub(r"[^\w.\- ()]", "_", name).strip()
    return name[:180] or "document.txt"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    doc_id: Optional[str] = None
    top_k: int = Field(default=6, ge=1, le=20)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend dashboard not found.")
    return FileResponse(str(index_file))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    provider_info = llm_client.resolve_provider()
    docs = db.list_documents()
    return {
        "status": "ok",
        "llm_provider": provider_info["provider"],
        "llm_model": provider_info["model"],
        "embedding_backend": search_engine.active_backend,
        "max_file_size_mb": MAX_FILE_SIZE_MB,
        "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
        "document_count": len(docs),
    }


@app.post("/api/upload")
async def upload_documents(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
) -> JSONResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for upload.")

    uploaded: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for upload in files:
        safe_name = _sanitize_filename(upload.filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append(
                {
                    "filename": safe_name,
                    "error": f"Unsupported file format '{ext or 'unknown'}'. Allowed: PDF, DOCX, TXT.",
                }
            )
            await upload.close()
            continue

        doc_id = str(uuid.uuid4())
        stored_filename = f"{doc_id}{ext}"
        dest_path = (UPLOAD_DIR / stored_filename).resolve()

        # Ensure resolved path remains inside UPLOAD_DIR
        if dest_path.parent != UPLOAD_DIR:
            errors.append({"filename": safe_name, "error": "Invalid storage path."})
            await upload.close()
            continue

        total_bytes = 0
        exceeded_limit = False
        try:
            with dest_path.open("wb") as out_file:
                while True:
                    chunk = await upload.read(1024 * 512)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > MAX_FILE_SIZE_BYTES:
                        exceeded_limit = True
                        break
                    out_file.write(chunk)
        finally:
            await upload.close()

        if exceeded_limit:
            dest_path.unlink(missing_ok=True)
            errors.append(
                {
                    "filename": safe_name,
                    "error": f"File exceeds the {MAX_FILE_SIZE_MB} MB size limit.",
                }
            )
            continue

        try:
            verified_mime = validate_file_content(
                dest_path,
                ext,
                declared_mime=(upload.content_type or "").lower(),
            )
        except DocumentValidationError as exc:
            dest_path.unlink(missing_ok=True)
            errors.append({"filename": safe_name, "error": str(exc)})
            continue

        doc_record = db.create_document(
            doc_id=doc_id,
            filename=safe_name,
            stored_filename=stored_filename,
            file_type=ext.lstrip(".").upper(),
            mime_type=verified_mime,
            file_size=total_bytes,
        )

        background_tasks.add_task(
            process_document_pipeline,
            doc_id=doc_id,
            file_path=dest_path,
            filename=safe_name,
            file_type=ext,
            db=db,
            search_engine=search_engine,
        )
        uploaded.append(doc_record)

    if not uploaded and errors:
        return JSONResponse(status_code=400, content={"uploaded": [], "errors": errors})

    return JSONResponse(status_code=202, content={"uploaded": uploaded, "errors": errors})


@app.get("/api/documents")
async def list_documents() -> dict[str, Any]:
    return {"documents": db.list_documents()}


@app.get("/api/documents/{doc_id}")
async def get_document(doc_id: str) -> dict[str, Any]:
    _validate_doc_id(doc_id)
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document": doc}


@app.get("/api/documents/{doc_id}/status")
async def get_document_status(doc_id: str) -> dict[str, Any]:
    _validate_doc_id(doc_id)
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "status": doc["status"],
        "progress": doc["progress"],
        "status_message": doc["status_message"],
        "error_message": doc["error_message"],
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict[str, Any]:
    _validate_doc_id(doc_id)
    deleted = db.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    stored_path = (UPLOAD_DIR / deleted["stored_filename"]).resolve()
    if stored_path.parent == UPLOAD_DIR and stored_path.exists():
        stored_path.unlink(missing_ok=True)

    search_engine.delete_document_index(doc_id)
    return {"deleted": True, "id": doc_id, "filename": deleted["filename"]}


@app.post("/api/search")
async def semantic_search_endpoint(payload: SearchRequest) -> dict[str, Any]:
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    target_doc_id = None
    if payload.doc_id:
        _validate_doc_id(payload.doc_id)
        doc = db.get_document(payload.doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        if doc["status"] != "completed":
            raise HTTPException(
                status_code=409,
                detail="Document is still processing. Please wait until analysis completes.",
            )
        target_doc_id = payload.doc_id
        results = search_engine.search(query, doc_id=target_doc_id, top_k=payload.top_k)
    else:
        completed_ids = [d["id"] for d in db.list_documents() if d["status"] == "completed"]
        results = search_engine.search(query, doc_ids=completed_ids, top_k=payload.top_k)

    return {
        "query": query,
        "doc_id": target_doc_id,
        "backend": search_engine.active_backend,
        "results": results,
    }


@app.get("/api/documents/{doc_id}/chat")
async def get_chat_history(doc_id: str) -> dict[str, Any]:
    _validate_doc_id(doc_id)
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"document_id": doc_id, "messages": db.get_chat_history(doc_id)}


@app.delete("/api/documents/{doc_id}/chat")
async def clear_chat_history(doc_id: str) -> dict[str, Any]:
    _validate_doc_id(doc_id)
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    db.clear_chat_history(doc_id)
    return {"cleared": True, "document_id": doc_id}


@app.post("/api/documents/{doc_id}/chat")
async def ask_document_question(doc_id: str, payload: ChatRequest) -> dict[str, Any]:
    _validate_doc_id(doc_id)
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    if doc["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail="Document is still being analyzed. Please try again in a moment.",
        )

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history_before = db.get_chat_history(doc_id, limit=20)
    user_msg = db.add_chat_message(doc_id, "user", question)

    result = answer_question(
        doc_id=doc_id,
        doc_filename=doc["filename"],
        question=question,
        chat_history=history_before,
        search_engine=search_engine,
    )

    assistant_msg = db.add_chat_message(
        doc_id,
        "assistant",
        result["answer"],
        sources=result["sources"],
    )

    return {
        "document_id": doc_id,
        "user_message": user_msg,
        "assistant_message": assistant_msg,
        "found_in_document": result["found_in_document"],
        "ai_mode": result["ai_mode"],
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
