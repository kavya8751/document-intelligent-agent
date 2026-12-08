"""AI & Local NLP document summarization and structural analysis."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.llm_client import STOPWORDS, extract_json_object, llm_client, split_sentences
from backend.semantic_search import SemanticSearchEngine


def _sample_document_text(text: str, max_chars: int = 22000) -> str:
    """Take representative beginning, middle, and ending slices for long documents."""
    if len(text) <= max_chars:
        return text
    chunk = max_chars // 3
    mid_start = max(0, (len(text) // 2) - (chunk // 2))
    return (
        text[:chunk]
        + "\n\n[... middle excerpt ...]\n\n"
        + text[mid_start : mid_start + chunk]
        + "\n\n[... closing excerpt ...]\n\n"
        + text[-chunk:]
    )


def _rank_sentences_mmr(
    sentences: list[str],
    search_engine: SemanticSearchEngine,
    top_n: int,
    diversity: float = 0.72,
) -> list[tuple[int, str, float]]:
    """Rank sentences using centrality + Maximal Marginal Relevance (MMR)."""
    if not sentences:
        return []
    # Cap sentence pool to keep local processing fast on huge documents
    pool = sentences[:220]
    embeddings = search_engine.encode_texts(pool)
    if embeddings is not None and len(embeddings) == len(pool):
        sim_matrix = np.dot(embeddings, embeddings.T)
    else:
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            tfidf = vectorizer.fit_transform(pool)
            sim_matrix = cosine_similarity(tfidf)
        except ValueError:
            return [(i, s, 1.0) for i, s in enumerate(pool[:top_n])]

    # Centrality score (LexRank-style average similarity)
    centrality = sim_matrix.mean(axis=1)
    # Slight positional boost for opening and closing sentences
    n = len(pool)
    for i in range(n):
        if i < 3 or i >= n - 3:
            centrality[i] *= 1.12

    selected: list[int] = []
    remaining = list(range(n))
    limit = min(top_n, n)

    while remaining and len(selected) < limit:
        if not selected:
            best_idx = max(remaining, key=lambda idx: float(centrality[idx]))
        else:
            best_idx = max(
                remaining,
                key=lambda idx: (
                    diversity * float(centrality[idx])
                    - (1.0 - diversity) * max(float(sim_matrix[idx][s]) for s in selected)
                ),
            )
        selected.append(best_idx)
        remaining.remove(best_idx)

    selected.sort()
    return [(idx, pool[idx], float(centrality[idx])) for idx in selected]


def _extract_structure(pages: list[dict[str, Any]], full_text: str) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()

    for line in full_text.splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) > 85 or len(candidate) < 4:
            continue
        is_numbered = bool(re.match(r"^(\d+(\.\d+)*\.?\s+|[IVX]+\.\s+)[A-Z]", candidate))
        is_title_like = (
            not candidate.endswith((".", ",", ";", ":"))
            and len(candidate.split()) <= 10
            and (candidate.isupper() or candidate.istitle() or is_numbered)
        )
        if is_title_like and candidate.lower() not in seen:
            seen.add(candidate.lower())
            headings.append(candidate)
        if len(headings) >= 12:
            break

    if not headings:
        for p in pages[:10]:
            hint = (p.get("section_hint") or "").strip()
            if hint and hint.lower() not in seen:
                seen.add(hint.lower())
                headings.append(f"Page {p['page_number']}: {hint}")

    if not headings:
        headings.append(f"Document organized across {max(1, len(pages))} section(s)/page(s)")
    return headings


def _local_summarize_and_analyze(
    full_text: str,
    pages: list[dict[str, Any]],
    search_engine: SemanticSearchEngine,
) -> dict[str, Any]:
    sentences = split_sentences(full_text)
    if not sentences:
        snippet = full_text[:400].strip()
        return {
            "short_summary": snippet,
            "detailed_summary": full_text[:1200].strip(),
            "analysis": {
                "key_points": [snippet] if snippet else [],
                "main_ideas": [],
                "important_findings": [],
                "document_structure": _extract_structure(pages, full_text),
                "advantages_and_disadvantages": {
                    "applicable": False,
                    "advantages": [],
                    "disadvantages": [],
                },
                "conclusions": [],
            },
        }

    short_ranked = _rank_sentences_mmr(sentences, search_engine, top_n=4, diversity=0.68)
    detailed_ranked = _rank_sentences_mmr(sentences, search_engine, top_n=10, diversity=0.72)

    short_summary = " ".join(item[1] for item in short_ranked)
    detailed_sentences = [item[1] for item in detailed_ranked]
    # Group detailed summary into readable 3-4 sentence paragraphs
    paragraphs = [
        " ".join(detailed_sentences[i : i + 3])
        for i in range(0, len(detailed_sentences), 3)
    ]
    detailed_summary = "\n\n".join(paragraphs)

    # Findings: quantitative or analytical statements
    finding_markers = re.compile(
        r"\b(found|showed|shows|demonstrate|demonstrates|result|results|indicate|indicates|"
        r"reveal|reveals|report|reports|observed|increase|decrease|growth|percent|rate|data|study|analysis)\b|\d+%",
        re.IGNORECASE,
    )
    findings = [s for s in sentences if finding_markers.search(s)][:6]
    if not findings:
        findings = [item[1] for item in detailed_ranked[:4]]

    # Advantages and disadvantages detection
    adv_pattern = re.compile(
        r"\b(advantage|advantages|benefit|benefits|strength|strengths|pro|pros|improve|improves|"
        r"efficient|efficiency|effective|opportunity|opportunities|positive|gain|gains)\b",
        re.IGNORECASE,
    )
    disadv_pattern = re.compile(
        r"\b(disadvantage|disadvantages|drawback|drawbacks|limitation|limitations|weakness|"
        r"weaknesses|risk|risks|challenge|challenges|con|cons|concern|concerns|costly|problem)\b",
        re.IGNORECASE,
    )
    advantages = [s for s in sentences if adv_pattern.search(s)][:5]
    disadvantages = [s for s in sentences if disadv_pattern.search(s)][:5]
    has_pros_cons = bool(advantages or disadvantages)

    # Conclusions: explicit markers or closing sentences
    conclusion_pattern = re.compile(
        r"\b(conclu|overall|in summary|to summarize|therefore|thus|ultimately|recommend|takeaway|finally)\b",
        re.IGNORECASE,
    )
    conclusions = [s for s in sentences if conclusion_pattern.search(s)][:5]
    if not conclusions:
        conclusions = sentences[-3:]

    # Key points & main ideas
    key_points = [item[1] for item in detailed_ranked[:6]]
    # Extract top thematic keywords for main ideas
    try:
        vec = TfidfVectorizer(stop_words=list(STOPWORDS), ngram_range=(1, 2), max_features=8)
        vec.fit([full_text])
        top_terms = vec.get_feature_names_out().tolist()
    except ValueError:
        top_terms = []

    main_ideas = [item[1] for item in short_ranked[:3]]
    if top_terms and len(main_ideas) < 4:
        main_ideas.append(f"Primary themes revolve around: {', '.join(top_terms[:6])}.")

    return {
        "short_summary": short_summary,
        "detailed_summary": detailed_summary,
        "analysis": {
            "key_points": key_points,
            "main_ideas": main_ideas,
            "important_findings": findings,
            "document_structure": _extract_structure(pages, full_text),
            "advantages_and_disadvantages": {
                "applicable": has_pros_cons,
                "advantages": advantages,
                "disadvantages": disadvantages,
            },
            "conclusions": conclusions,
        },
    }


def summarize_and_analyze(
    *,
    full_text: str,
    pages: list[dict[str, Any]],
    filename: str,
    search_engine: SemanticSearchEngine,
) -> tuple[dict[str, Any], str]:
    """Generate short & detailed summaries plus structured document analysis."""
    sample = _sample_document_text(full_text)
    system_prompt = (
        "You are an expert NLP Document Analyst. Analyze the provided document accurately and "
        "return ONLY a valid JSON object without markdown wrappers. Write summaries in clear, "
        "simple, accessible language grounded strictly in the document."
    )
    user_prompt = f"""Analyze the following document ({filename}) and return a JSON object with this exact schema:
{{
  "short_summary": "3-5 clear sentences summarizing the entire document.",
  "detailed_summary": "2-4 well-structured paragraphs covering context, core content, details, and outcomes.",
  "analysis": {{
    "key_points": ["5 to 7 concise key takeaways"],
    "main_ideas": ["3 to 5 overarching themes or central ideas"],
    "important_findings": ["3 to 6 concrete findings, metrics, or evidence from the text"],
    "document_structure": ["Ordered list of detected sections/parts of the document"],
    "advantages_and_disadvantages": {{
      "applicable": true,
      "advantages": ["List advantages/benefits mentioned, or empty array if not applicable"],
      "disadvantages": ["List disadvantages/risks/limitations mentioned, or empty array if not applicable"]
    }},
    "conclusions": ["2 to 4 final conclusions or recommendations from the document"]
  }}
}}

Document Text:
\"\"\"
{sample}
\"\"\""""

    raw_response, provider_label = llm_client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=2200,
        json_mode=True,
    )
    parsed = extract_json_object(raw_response or "")
    if parsed and parsed.get("short_summary") and parsed.get("detailed_summary"):
        analysis = parsed.get("analysis") or {}
        adv_dis = analysis.get("advantages_and_disadvantages") or {}
        normalized = {
            "short_summary": str(parsed["short_summary"]).strip(),
            "detailed_summary": str(parsed["detailed_summary"]).strip(),
            "analysis": {
                "key_points": list(analysis.get("key_points") or []),
                "main_ideas": list(analysis.get("main_ideas") or []),
                "important_findings": list(analysis.get("important_findings") or []),
                "document_structure": list(analysis.get("document_structure") or _extract_structure(pages, full_text)),
                "advantages_and_disadvantages": {
                    "applicable": bool(adv_dis.get("applicable", bool(adv_dis.get("advantages") or adv_dis.get("disadvantages")))),
                    "advantages": list(adv_dis.get("advantages") or []),
                    "disadvantages": list(adv_dis.get("disadvantages") or []),
                },
                "conclusions": list(analysis.get("conclusions") or []),
            },
        }
        return normalized, provider_label

    return _local_summarize_and_analyze(full_text, pages, search_engine), "local-nlp"
