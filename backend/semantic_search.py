"""Semantic embedding generation and FAISS vector search engine."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None  # type: ignore[assignment]


class SemanticSearchEngine:
    """Manages chunk embeddings, FAISS vector indices, and semantic retrieval."""

    def __init__(self, vector_store_dir: str | Path, model_name: Optional[str] = None) -> None:
        self.vector_store_dir = Path(vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self._model: Any = None
        self._model_failed = False
        self._lock = threading.Lock()

    def _get_embedder(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_failed or SentenceTransformer is None:
            return None
        with self._lock:
            if self._model is not None:
                return self._model
            if self._model_failed:
                return None
            try:
                self._model = SentenceTransformer(self.model_name)
                return self._model
            except Exception:
                self._model_failed = True
                return None

    @property
    def active_backend(self) -> str:
        if self._get_embedder() is not None and faiss is not None:
            return f"sentence-transformers ({self.model_name}) + FAISS"
        if self._get_embedder() is not None:
            return f"sentence-transformers ({self.model_name}) + NumPy"
        return "TF-IDF Cosine Fallback"

    def encode_texts(self, texts: list[str]) -> Optional[np.ndarray]:
        """Encode strings into L2-normalized float32 embeddings."""
        if not texts:
            return None
        embedder = self._get_embedder()
        if embedder is None:
            return None
        vectors = embedder.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype="float32")

    def _index_path(self, doc_id: str) -> Path:
        return self.vector_store_dir / f"{doc_id}.faiss"

    def _vectors_path(self, doc_id: str) -> Path:
        return self.vector_store_dir / f"{doc_id}.npy"

    def _meta_path(self, doc_id: str) -> Path:
        return self.vector_store_dir / f"{doc_id}.json"

    def index_document(self, doc_id: str, filename: str, chunks: list[dict[str, Any]]) -> str:
        """Embed chunks and persist FAISS index + metadata to vector_store."""
        if not chunks:
            return "empty"

        texts = [c["content"] for c in chunks]
        metadata = [
            {
                "document_id": doc_id,
                "filename": filename,
                "chunk_index": c["chunk_index"],
                "page_number": c.get("page_number", 1),
                "section_title": c.get("section_title", ""),
                "content": c["content"],
            }
            for c in chunks
        ]
        self._meta_path(doc_id).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        embeddings = self.encode_texts(texts)
        if embeddings is not None and len(embeddings) > 0:
            np.save(self._vectors_path(doc_id), embeddings)
            if faiss is not None:
                dim = int(embeddings.shape[1])
                index = faiss.IndexFlatIP(dim)
                index.add(embeddings)
                faiss.write_index(index, str(self._index_path(doc_id)))
                return f"faiss:{self.model_name}"
            return f"numpy:{self.model_name}"

        return "tfidf-fallback"

    def _search_single_doc(
        self,
        doc_id: str,
        query: str,
        query_vector: Optional[np.ndarray],
        top_k: int,
    ) -> list[dict[str, Any]]:
        meta_file = self._meta_path(doc_id)
        if not meta_file.exists():
            return []
        metadata: list[dict[str, Any]] = json.loads(meta_file.read_text(encoding="utf-8"))
        if not metadata:
            return []

        k = min(top_k, len(metadata))
        index_file = self._index_path(doc_id)
        vectors_file = self._vectors_path(doc_id)

        if query_vector is not None and faiss is not None and index_file.exists():
            index = faiss.read_index(str(index_file))
            scores, indices = index.search(query_vector, k)
            results: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(metadata):
                    continue
                item = dict(metadata[idx])
                item["score"] = round(float(max(0.0, score)), 4)
                results.append(item)
            return results

        if query_vector is not None and vectors_file.exists():
            doc_vectors = np.load(vectors_file)
            sims = np.dot(doc_vectors, query_vector[0])
            top_indices = np.argsort(sims)[::-1][:k]
            return [
                {**metadata[int(i)], "score": round(float(max(0.0, sims[int(i)])), 4)}
                for i in top_indices
            ]

        # TF-IDF fallback if sentence-transformers or vector files are unavailable
        corpus = [m["content"] for m in metadata]
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            matrix = vectorizer.fit_transform(corpus + [query])
        except ValueError:
            return []
        sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        top_indices = np.argsort(sims)[::-1][:k]
        return [
            {**metadata[int(i)], "score": round(float(max(0.0, sims[int(i)])), 4)}
            for i in top_indices
        ]

    def search(
        self,
        query: str,
        *,
        doc_id: Optional[str] = None,
        doc_ids: Optional[list[str]] = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Semantic search over one document or across all indexed documents."""
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        query_vec = self.encode_texts([clean_query])
        if doc_id:
            target_ids = [doc_id]
        elif doc_ids is not None:
            target_ids = doc_ids
        else:
            target_ids = [p.stem for p in self.vector_store_dir.glob("*.json")]

        aggregated: list[dict[str, Any]] = []
        for tid in target_ids:
            aggregated.extend(self._search_single_doc(tid, clean_query, query_vec, top_k))

        aggregated.sort(key=lambda x: x["score"], reverse=True)
        return aggregated[:top_k]

    def delete_document_index(self, doc_id: str) -> None:
        """Remove persisted FAISS index, vectors, and metadata for a document."""
        for path in (self._index_path(doc_id), self._vectors_path(doc_id), self._meta_path(doc_id)):
            if path.exists():
                path.unlink()
