"""Unified LLM provider client with automatic fallback to Local NLP."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional

import httpx


STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "also", "may", "might", "must", "shall",
    "within", "without", "using", "used", "based", "however", "therefore", "thus",
}


def split_sentences(text: str) -> list[str]:
    """Split text into clean, readable sentences without breaking common abbreviations."""
    if not text:
        return []
    # Protect common abbreviations and decimal numbers from naive splitting
    protected = re.sub(
        r"\b(Dr|Mr|Mrs|Ms|Prof|Inc|Ltd|Co|Corp|Vs|vs|etc|e\.g|i\.e|Fig|No|Vol|pp)\.",
        r"\1<DOT>",
        text,
    )
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_parts = re.split(r"(?<=[.!?])\s+|\n{2,}", protected)
    sentences: list[str] = []
    for part in raw_parts:
        restored = part.replace("<DOT>", ".").strip()
        restored = re.sub(r"\s+", " ", restored)
        if len(restored) >= 20:
            sentences.append(restored)
    return sentences


def extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Safely parse JSON from an LLM response (including fenced markdown blocks)."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class LLMClient:
    """Routes AI calls to OpenAI, Gemini, Ollama, or reports Local NLP mode."""

    def __init__(self) -> None:
        self._ollama_available_cache: Optional[bool] = None

    def _is_ollama_reachable(self, base_url: str) -> bool:
        if self._ollama_available_cache is not None:
            return self._ollama_available_cache
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
            self._ollama_available_cache = resp.status_code == 200
        except Exception:
            self._ollama_available_cache = False
        return self._ollama_available_cache

    def resolve_provider(self) -> dict[str, str]:
        preferred = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        ollama_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip()

        if preferred == "local":
            return {"provider": "local", "model": "Local NLP + Sentence Transformers"}

        if preferred == "openai" and openai_key:
            return {
                "provider": "openai",
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            }
        if preferred == "gemini" and gemini_key:
            return {
                "provider": "gemini",
                "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            }
        if preferred == "ollama" and self._is_ollama_reachable(ollama_url):
            return {
                "provider": "ollama",
                "model": os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
            }

        if preferred == "auto":
            if openai_key:
                return {
                    "provider": "openai",
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
                }
            if gemini_key:
                return {
                    "provider": "gemini",
                    "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
                }
            if self._is_ollama_reachable(ollama_url):
                return {
                    "provider": "ollama",
                    "model": os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
                }

        return {"provider": "local", "model": "Local NLP + Sentence Transformers"}

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1800,
        json_mode: bool = False,
    ) -> tuple[Optional[str], str]:
        """Call the configured LLM provider. Returns (text_or_none, provider_label)."""
        info = self.resolve_provider()
        provider = info["provider"]
        model = info["model"]

        if provider == "local":
            return None, "local-nlp"

        try:
            if provider == "openai":
                text = self._call_openai(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                return text, f"openai:{model}"

            if provider == "gemini":
                text = self._call_gemini(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
                return text, f"gemini:{model}"

            if provider == "ollama":
                text = self._call_ollama(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    model=model,
                    temperature=temperature,
                    json_mode=json_mode,
                )
                return text, f"ollama:{model}"
        except Exception:
            # Never crash document pipeline if an external API temporarily fails
            return None, "local-nlp"

        return None, "local-nlp"

    def _call_openai(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> Optional[str]:
        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not api_key:
            return None
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _call_gemini(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> Optional[str]:
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not api_key:
            return None
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            generation_config["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts).strip() or None

    def _call_ollama(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        json_mode: bool,
    ) -> Optional[str]:
        base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip().rstrip("/")
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"
        resp = httpx.post(f"{base_url}/api/chat", json=payload, timeout=90.0)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content")


llm_client = LLMClient()
