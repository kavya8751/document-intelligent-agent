"""Document-grounded RAG question answering and conversational chatbot."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.llm_client import STOPWORDS, llm_client, split_sentences
from backend.semantic_search import SemanticSearchEngine


NOT_FOUND_MESSAGE = (
    "I could not find information answering that question in the uploaded document. "
    "Try rephrasing your question or asking about topics covered in the summary."
)


def _content_terms(text: str) -> set[str]:
    tokens = re.findall(r"\b[a-zA-Z0-9]{3,}\b", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def _expand_followup_query(question: str, chat_history: list[dict[str, Any]]) -> str:
    """Include recent user turn context when the user asks a short or pronoun follow-up."""
    q_clean = question.strip()
    if not chat_history:
        return q_clean

    has_followup_ref = bool(
        re.search(r"\b(it|its|they|them|their|this|that|these|those|he|she|more|elaborate|explain)\b", q_clean.lower())
    )
    if len(q_clean.split()) <= 7 or has_followup_ref:
        previous_users = [m["content"] for m in chat_history if m.get("role") == "user"]
        if previous_users:
            return f"{previous_users[-1]} {q_clean}"
    return q_clean


def _format_sources(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for p in passages:
        sources.append(
            {
                "page_number": p.get("page_number", 1),
                "section_title": p.get("section_title", ""),
                "chunk_index": p.get("chunk_index", 0),
                "score": p.get("score", 0.0),
                "excerpt": p.get("content", "")[:260].strip(),
            }
        )
    return sources


def _local_grounded_qa(
    question: str,
    passages: list[dict[str, Any]],
    search_engine: SemanticSearchEngine,
) -> tuple[str, bool]:
    """Synthesize a grounded answer from retrieved passages using sentence-level semantic scoring."""
    q_terms = _content_terms(question)
    top_score = passages[0]["score"] if passages else 0.0

    # Collect candidate sentences from top passages along with page attribution
    sentence_records: list[dict[str, Any]] = []
    for passage in passages:
        page_num = passage.get("page_number", 1)
        for sent in split_sentences(passage.get("content", "")):
            sentence_records.append({"text": sent, "page": page_num, "passage_score": passage["score"]})

    if not sentence_records:
        return NOT_FOUND_MESSAGE, False

    texts = [rec["text"] for rec in sentence_records]
    q_vec = search_engine.encode_texts([question])
    s_vecs = search_engine.encode_texts(texts)

    if q_vec is not None and s_vecs is not None:
        sims = np.dot(s_vecs, q_vec[0]).tolist()
        min_semantic_threshold = 0.24
    else:
        vec = TfidfVectorizer(stop_words="english")
        try:
            mat = vec.fit_transform(texts + [question])
            sims = cosine_similarity(mat[-1], mat[:-1]).flatten().tolist()
        except ValueError:
            sims = [0.0] * len(texts)
        min_semantic_threshold = 0.08

    scored: list[tuple[float, dict[str, Any]]] = []
    for rec, sim in zip(sentence_records, sims):
        sent_terms = _content_terms(rec["text"])
        overlap = len(q_terms & sent_terms) / max(1, len(q_terms))
        combined = float(sim) + (0.22 * overlap) + (0.15 * rec["passage_score"])
        scored.append((combined, rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_combined = scored[0][0]
    has_any_overlap = any(bool(q_terms & _content_terms(p.get("content", ""))) for p in passages[:3])

    if best_combined < min_semantic_threshold and not has_any_overlap and top_score < 0.22:
        return NOT_FOUND_MESSAGE, False

    chosen: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    for score, rec in scored:
        norm = rec["text"].lower()
        if norm in seen_texts:
            continue
        if chosen and score < best_combined * 0.55:
            continue
        seen_texts.add(norm)
        chosen.append(rec)
        if len(chosen) >= 4:
            break

    if not chosen:
        return NOT_FOUND_MESSAGE, False

    lines = ["Based on the uploaded document:"]
    for rec in chosen:
        lines.append(f"- {rec['text']} (Page {rec['page']})")
    return "\n".join(lines), True


def answer_question(
    *,
    doc_id: str,
    doc_filename: str,
    question: str,
    chat_history: list[dict[str, Any]],
    search_engine: SemanticSearchEngine,
) -> dict[str, Any]:
    """Answer a user's question grounded strictly in the selected document."""
    retrieval_query = _expand_followup_query(question, chat_history)
    passages = search_engine.search(retrieval_query, doc_id=doc_id, top_k=5)

    if not passages:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "found_in_document": False,
            "ai_mode": "local-nlp",
        }

    # Check whether the retrieved passages have minimal relevance
    q_terms = _content_terms(retrieval_query)
    overlap_exists = any(bool(q_terms & _content_terms(p.get("content", ""))) for p in passages)
    if passages[0]["score"] < 0.14 and not overlap_exists:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": _format_sources(passages[:2]),
            "found_in_document": False,
            "ai_mode": "local-nlp",
        }

    context_blocks = []
    for idx, p in enumerate(passages, start=1):
        sec = f" | Section: {p['section_title']}" if p.get("section_title") else ""
        context_blocks.append(
            f"[Passage {idx} | Page {p.get('page_number', 1)}{sec} | Relevance {p['score']:.2f}]\n{p['content']}"
        )
    context_str = "\n\n".join(context_blocks)

    history_lines = []
    for msg in chat_history[-6:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        history_lines.append(f"{role}: {msg.get('content', '')}")
    history_str = "\n".join(history_lines) if history_lines else "No previous turns."

    system_prompt = (
        "You are a precise Document Intelligence Assistant. Answer the user's question "
        "STRICTLY using the retrieved document passages below. "
        "Always cite page numbers like (Page 2) when referencing facts. "
        "If the retrieved passages do NOT contain the answer, clearly state that the "
        "information was not found in the uploaded document—do NOT guess or use outside knowledge."
    )
    user_prompt = f"""Document: {doc_filename}

Recent Conversation:
{history_str}

Retrieved Document Passages:
{context_str}

User Question: {question}

Provide a clear, accurate, well-structured answer grounded only in the passages above."""

    llm_answer, provider_label = llm_client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.15,
        max_tokens=900,
        json_mode=False,
    )

    if llm_answer:
        not_found_phrases = (
            "not found in the",
            "does not contain",
            "cannot find",
            "no information in the document",
            "not mentioned in the",
        )
        found = not any(phrase in llm_answer.lower() for phrase in not_found_phrases)
        return {
            "answer": llm_answer.strip(),
            "sources": _format_sources(passages),
            "found_in_document": found,
            "ai_mode": provider_label,
        }

    local_answer, found = _local_grounded_qa(question, passages, search_engine)
    return {
        "answer": local_answer,
        "sources": _format_sources(passages[:3] if found else passages[:2]),
        "found_in_document": found,
        "ai_mode": "local-nlp",
    }
