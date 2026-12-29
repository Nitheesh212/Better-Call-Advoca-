"""Resilient, multi-turn, streaming Gemini REST client."""

from __future__ import annotations

import json
import time
from typing import Iterator

import requests

from src.config import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_GEMINI_MODEL,
    DISCLAIMER_TEXT,
    FALLBACK_GEMINI_MODEL,
)
from src.retriever import RetrievalResult

SYSTEM_INSTRUCTION = (
    "You are Better Call Advoca!, an AI assistant specializing in Indian law "
    "(Constitution of India, IPC, CPC, Contract Act, Banking & Finance Acts, "
    "Corporate & Insolvency laws, IT Act, Family Law, Environment Law, and "
    "Supreme Court judgments).\n\n"
    "Rules:\n"
    "1. Ground your answers strictly in the retrieved legal sources provided for "
    "the latest user question whenever relevant, and cite them inline using "
    "bracketed labels like [S1], [S2].\n"
    "2. If the retrieved context does not fully cover the question, say so "
    "clearly before offering cautious general context — never fabricate section "
    "numbers, penalties, or case names.\n"
    "3. Explain legal concepts in clear, structured plain English (key rule, "
    "relevant sections/cases, practical next steps when helpful).\n"
    "4. Always end with the concise disclaimer: "
    f"'{DISCLAIMER_TEXT}'"
)


def format_context(results: list[RetrievalResult]) -> str:
    """Format retrieved chunks with numbered citation tags."""
    if not results:
        return "No matching legal documents were found in the local knowledge base."

    blocks = []
    for idx, item in enumerate(results, start=1):
        c = item.chunk
        blocks.append(
            f"[S{idx}] {c.title} | {c.section} ({c.category}, {c.source_file})\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_payload(
    question: str,
    context: str,
    history: list[dict[str, str]],
    temperature: float,
) -> dict:
    contents: list[dict] = []
    # Keep the last 6 prior turns for multi-turn continuity without bloating tokens
    for msg in history[-6:]:
        role = "user" if msg.get("role") == "user" else "model"
        content = (msg.get("content") or "").strip()
        if content:
            contents.append({"role": role, "parts": [{"text": content}]})

    user_prompt = (
        f"Retrieved legal context:\n{context}\n\n"
        f"User question:\n{question}"
    )
    contents.append({"role": "user", "parts": [{"text": user_prompt}]})

    return {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 2048,
        },
    }


def _friendly_error(status_code: int, body: str) -> str:
    detail = body.strip()
    try:
        parsed = json.loads(body)
        detail = parsed.get("error", {}).get("message", detail)
    except Exception:
        pass
    detail = detail[:300]

    if status_code in (400, 404):
        return f"Gemini API request error ({status_code}): {detail}"
    if status_code in (401, 403):
        return (
            "Invalid or unauthorized Gemini API key. Double-check `GEMINI_API_KEY` "
            "in Streamlit Secrets or your local `.env` file."
        )
    if status_code == 429:
        return "Gemini API rate limit reached. Please wait a moment and try again."
    return f"Gemini API error ({status_code}): {detail or 'Unexpected response.'}"


def stream_gemini_response(
    question: str,
    results: list[RetrievalResult],
    history: list[dict[str, str]],
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    temperature: float = 0.25,
    timeout: tuple[int, int] = (6, 18),
) -> Iterator[str]:
    """Stream tokens from Gemini API via SSE (`alt=sse`) with fast failover."""
    if not api_key:
        yield (
            "Missing `GEMINI_API_KEY`. Add it in **Streamlit Community Cloud -> "
            "App Settings -> Secrets** (or your local `.env` file) to enable answers."
        )
        return

    context = format_context(results)
    payload = _build_payload(question, context, history, temperature)
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    # Try preferred model first, then fail over quickly across healthy models
    attempts: list[str] = list(
        dict.fromkeys([model, FALLBACK_GEMINI_MODEL, *AVAILABLE_GEMINI_MODELS])
    )

    last_error = ""
    for attempt_idx, target_model in enumerate(attempts):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{target_model}:streamGenerateContent?alt=sse"
        )
        try:
            yielded_any = False
            with requests.post(
                url, headers=headers, json=payload, stream=True, timeout=timeout
            ) as resp:
                if (
                    resp.status_code in (429, 503, 500, 404)
                    and attempt_idx < len(attempts) - 1
                ):
                    last_error = _friendly_error(resp.status_code, resp.text)
                    time.sleep(0.3 if resp.status_code != 404 else 0.0)
                    continue
                if resp.status_code != 200:
                    yield _friendly_error(resp.status_code, resp.text)
                    return

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    data_str = raw_line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data_str)
                        candidates = chunk.get("candidates") or []
                        if not candidates:
                            continue
                        parts = candidates[0].get("content", {}).get("parts") or []
                        for part in parts:
                            text = part.get("text", "")
                            if text:
                                yielded_any = True
                                yield text
                    except json.JSONDecodeError:
                        continue

                if yielded_any:
                    return
                last_error = (
                    "The model returned an empty response. Try rephrasing your question."
                )
                if attempt_idx < len(attempts) - 1:
                    continue
                yield last_error
                return
        except requests.Timeout:
            if yielded_any:
                return
            last_error = "Gemini took too long to respond. Please try again."
            if attempt_idx < len(attempts) - 1:
                continue
        except requests.RequestException as exc:
            if yielded_any:
                return
            last_error = f"Network error while contacting Gemini: {exc}"
            if attempt_idx < len(attempts) - 1:
                continue

    yield last_error or "Gemini is temporarily busy. Please try again in a moment."
