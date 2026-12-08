"""Automatic structured information extraction (metadata, entities, dates, numbers, facts)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer

from backend.llm_client import STOPWORDS, extract_json_object, llm_client, split_sentences


ORG_SUFFIXES = {
    "inc", "corp", "corporation", "llc", "ltd", "limited", "plc", "group",
    "university", "college", "institute", "institution", "department", "ministry",
    "agency", "commission", "committee", "council", "authority", "bank",
    "foundation", "association", "society", "organization", "organisation",
    "laboratories", "labs", "technologies", "systems", "solutions", "partners",
    "company", "co", "hospital", "center", "centre",
}

NON_ENTITY_STARTERS = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "While", "Which", "What", "However", "Therefore", "Moreover", "Furthermore",
    "Additionally", "In", "On", "At", "By", "For", "From", "With", "Without",
    "After", "Before", "During", "Under", "Over", "Between", "Among", "Through",
    "Table", "Figure", "Section", "Chapter", "Page", "Summary", "Conclusion",
    "Introduction", "Overview", "Appendix", "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday", "January", "February", "March",
    "April", "May", "June", "July", "August", "September", "October", "November", "December",
}

DATE_REGEX = re.compile(
    r"\b(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}"
    r"|\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
    r"|(?:19|20)\d{2}"
    r")\b"
)

METRIC_REGEX = re.compile(
    r"(?:[$€£¥₹]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|M|B|K))?"
    r"|\b\d+(?:\.\d+)?\s?%"
    r"|\b\d[\d,]*(?:\.\d+)?\s+(?:million|billion|thousand|users|customers|employees|items|units|days|months|years|hours|GB|MB|TB|ms|km|kg)\b)",
    re.IGNORECASE,
)


def _infer_title(full_text: str, metadata: dict[str, str], filename: str) -> str:
    if metadata.get("title") and len(metadata["title"]) > 2:
        return metadata["title"]
    for line in full_text.splitlines()[:12]:
        candidate = line.strip()
        if 4 <= len(candidate) <= 120 and not candidate.endswith("."):
            return candidate
    return Path(filename).stem.replace("_", " ").replace("-", " ").title()


def _infer_author(full_text: str, metadata: dict[str, str]) -> str:
    if metadata.get("author"):
        return metadata["author"]
    head = "\n".join(full_text.splitlines()[:25])
    patterns = [
        r"(?im)^(?:author|authors|written\s+by|prepared\s+by|by)\s*[:\-]?\s*([A-Z][a-zA-Z.\-']+(?:\s+[A-Z][a-zA-Z.\-']+){1,4})$",
        r"(?m)\bBy\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b",
    ]
    for pat in patterns:
        match = re.search(pat, head)
        if match:
            candidate = match.group(1).strip()
            if candidate.split()[0] not in NON_ENTITY_STARTERS:
                return candidate
    return "Not specified"


def _infer_date(full_text: str, metadata: dict[str, str]) -> str:
    raw_meta_date = metadata.get("creationDate") or metadata.get("modDate") or ""
    if raw_meta_date:
        # Handle PDF date format like D:20250615...
        pdf_match = re.search(r"(\d{4})(\d{2})(\d{2})", raw_meta_date)
        if raw_meta_date.startswith("D:") and pdf_match:
            return f"{pdf_match.group(1)}-{pdf_match.group(2)}-{pdf_match.group(3)}"
        return raw_meta_date[:10] if len(raw_meta_date) >= 10 else raw_meta_date

    head = "\n".join(full_text.splitlines()[:30])
    m = DATE_REGEX.search(head)
    return m.group(0) if m else "Not specified"


def _extract_keywords(full_text: str, top_k: int = 12) -> list[str]:
    if not full_text.strip():
        return []
    chunks = [full_text[i : i + 1200] for i in range(0, len(full_text), 1200)]
    try:
        vec = TfidfVectorizer(
            stop_words=list(STOPWORDS),
            ngram_range=(1, 2),
            max_features=80,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
        )
        matrix = vec.fit_transform(chunks)
        scores = matrix.mean(axis=0).A1
        features = vec.get_feature_names_out()
        ranked = sorted(zip(features, scores), key=lambda x: x[1], reverse=True)
    except ValueError:
        return []

    keywords: list[str] = []
    seen_words: set[str] = set()
    for term, _ in ranked:
        clean = term.strip()
        # Avoid redundant single words already covered by a strong bigram
        if clean not in seen_words and not any(clean in existing for existing in keywords):
            keywords.append(clean)
            seen_words.add(clean)
        if len(keywords) >= top_k:
            break
    return keywords


def _extract_names_and_orgs(full_text: str) -> list[dict[str, str]]:
    """Extract likely people names and organizations using pattern + suffix heuristics."""
    candidates: Counter[str] = Counter()
    # Multi-word capitalized phrases (e.g., "Google DeepMind", "Dr. Jane Smith", "Acme Corp")
    pattern = re.compile(
        r"\b(?:(?:Dr|Mr|Mrs|Ms|Prof)\.\s+)?[A-Z][a-zA-Z&.\-']+(?:\s+(?:of|and|for|the)?\s*[A-Z][a-zA-Z&.\-']+){1,4}\b"
    )
    for match in pattern.finditer(full_text):
        phrase = re.sub(r"\s+", " ", match.group(0)).strip(" .,:;")
        words = phrase.split()
        if not words or words[0] in NON_ENTITY_STARTERS:
            continue
        if len(phrase) < 4 or len(phrase) > 65:
            continue
        candidates[phrase] += 1

    # Also catch well-known uppercase acronyms (3-6 chars) near org context
    for acr in re.findall(r"\b[A-Z]{2,6}\b", full_text):
        if acr not in {"PDF", "DOCX", "TXT", "USA", "HTTP", "HTTPS", "JSON", "HTML", "CSS", "SQL", "API"}:
            candidates[acr] += 1

    entities: list[dict[str, str]] = []
    seen_lower: set[str] = set()
    for name, count in candidates.most_common(30):
        lower = name.lower()
        if lower in seen_lower:
            continue
        seen_lower.add(lower)
        tokens = [t.strip(".").lower() for t in name.split()]
        is_org = (
            any(tok in ORG_SUFFIXES for tok in tokens)
            or name.isupper()
            or "&" in name
        )
        entity_type = "Organization" if is_org else "Person / Entity"
        entities.append({"name": name, "type": entity_type, "mentions": str(count)})
        if len(entities) >= 15:
            break
    return entities


def _extract_dates_and_numbers(full_text: str) -> list[dict[str, str]]:
    sentences = split_sentences(full_text)
    results: list[dict[str, str]] = []
    seen_vals: set[str] = set()

    for sent in sentences:
        for d in DATE_REGEX.findall(sent):
            val = d.strip()
            if val not in seen_vals:
                seen_vals.add(val)
                results.append({"value": val, "category": "Date", "context": sent[:160]})
        for m in METRIC_REGEX.findall(sent):
            val = m.strip()
            if val not in seen_vals:
                seen_vals.add(val)
                cat = "Currency" if val[0] in "$€£¥₹" else ("Percentage" if "%" in val else "Metric")
                results.append({"value": val, "category": cat, "context": sent[:160]})
        if len(results) >= 18:
            break
    return results


def _local_extract_info(
    full_text: str,
    metadata: dict[str, str],
    filename: str,
    analysis: dict[str, Any],
) -> dict[str, Any]:
    keywords = _extract_keywords(full_text, top_k=12)
    topics = [kw.title() for kw in keywords[:6]]

    sentences = split_sentences(full_text)
    fact_pattern = re.compile(
        r"\b(is|are|was|were|includes?|provides?|shows?|found|accounts?|reached|totaled|concluded|recommends?)\b",
        re.IGNORECASE,
    )
    facts = [s for s in sentences if (re.search(r"\d", s) or fact_pattern.search(s))][:6]
    conclusions = list(analysis.get("conclusions") or [])
    key_facts_and_conclusions = facts[:4] + [c for c in conclusions if c not in facts][:3]

    return {
        "title": _infer_title(full_text, metadata, filename),
        "author": _infer_author(full_text, metadata),
        "date": _infer_date(full_text, metadata),
        "keywords": keywords,
        "main_topics": topics,
        "names_and_organizations": _extract_names_and_orgs(full_text),
        "dates_and_numbers": _extract_dates_and_numbers(full_text),
        "key_facts_and_conclusions": key_facts_and_conclusions,
    }


def extract_information(
    *,
    full_text: str,
    metadata: dict[str, str],
    filename: str,
    analysis: dict[str, Any],
) -> dict[str, Any]:
    """Extract structured document entities, metadata, keywords, and facts."""
    local_info = _local_extract_info(full_text, metadata, filename, analysis)
    sample = full_text[:16000]

    system_prompt = (
        "You are an information extraction specialist. Return ONLY a valid JSON object "
        "containing structured facts extracted strictly from the provided document."
    )
    user_prompt = f"""Extract important information from the document "{filename}" (File metadata: {metadata}).
Return a JSON object with this exact schema:
{{
  "title": "Document title",
  "author": "Author name(s) or 'Not specified'",
  "date": "Primary document date or 'Not specified'",
  "keywords": ["8 to 12 important keywords or keyphrases"],
  "main_topics": ["3 to 6 main topics covered"],
  "names_and_organizations": [
    {{"name": "Entity Name", "type": "Person or Organization", "mentions": "context"}}
  ],
  "dates_and_numbers": [
    {{"value": "Date or statistic", "category": "Date | Percentage | Currency | Metric", "context": "brief context"}}
  ],
  "key_facts_and_conclusions": ["4 to 7 key facts and conclusions from the document"]
}}

Document Text:
\"\"\"
{sample}
\"\"\""""

    raw_response, _ = llm_client.generate(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=1800,
        json_mode=True,
    )
    parsed = extract_json_object(raw_response or "")
    if parsed and parsed.get("title"):
        return {
            "title": str(parsed.get("title") or local_info["title"]),
            "author": str(parsed.get("author") or local_info["author"]),
            "date": str(parsed.get("date") or local_info["date"]),
            "keywords": list(parsed.get("keywords") or local_info["keywords"]),
            "main_topics": list(parsed.get("main_topics") or local_info["main_topics"]),
            "names_and_organizations": list(
                parsed.get("names_and_organizations") or local_info["names_and_organizations"]
            ),
            "dates_and_numbers": list(
                parsed.get("dates_and_numbers") or local_info["dates_and_numbers"]
            ),
            "key_facts_and_conclusions": list(
                parsed.get("key_facts_and_conclusions") or local_info["key_facts_and_conclusions"]
            ),
        }

    return local_info
