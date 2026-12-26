"""Minimal standard-library client for the Gemini ``generateContent`` endpoint."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib.parse import quote

from .env import load_dotenv
from .llm_http import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT, LLMResponseError, MissingAPIKeyError, post_json

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"


@dataclass
class GeminiResponse:
    text: str
    raw: Optional[Dict[str, Any]] = None


def _extract_text(resp: Dict[str, Any]) -> str:
    """Join ``candidates[0].content.parts[*].text``; raise if the prompt was blocked."""
    cands = resp.get("candidates") or []
    if not cands:
        reason = (resp.get("promptFeedback") or {}).get("blockReason", "no reason given")
        raise LLMResponseError(f"Gemini returned no candidates ({reason})")
    parts = (cands[0].get("content") or {}).get("parts") or []
    out = []
    for p in parts:
        t = p.get("text")
        if isinstance(t, str):
            out.append(t)
    return "".join(out).strip()


def generate_content(
    *,
    system_instruction: str,
    user_text: str,
    model: str,
    temperature: float = 0.6,
    max_output_tokens: int = 500,
    response_mime_type: Optional[str] = None,
    response_schema: Optional[Dict[str, Any]] = None,
    response_json_schema: Optional[Dict[str, Any]] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> GeminiResponse:
    """Call ``POST {base_url}/v1beta/models/{model}:generateContent``.

    The key comes from ``api_key``, ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``. Raises a subclass of
    ``LLMError`` on failure.
    """
    load_dotenv()
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment.")

    base_url = (base_url or os.environ.get("GEMINI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    url = f"{base_url}/v1beta/models/{quote(model, safe='')}:generateContent"

    generation_config: Dict[str, Any] = {
        "temperature": float(temperature),
        "maxOutputTokens": int(max_output_tokens),
    }
    is_gemma = model.startswith("gemma")
    # Gemma on AI Studio supports neither responseMimeType nor responseJsonSchema.
    if response_mime_type and not is_gemma:
        generation_config["responseMimeType"] = response_mime_type
    if response_schema is not None and not is_gemma:
        generation_config["responseSchema"] = response_schema
    if response_json_schema is not None and not is_gemma:
        # Structured outputs via responseJsonSchema only supported on Gemini models.
        generation_config["responseJsonSchema"] = response_json_schema

    # Gemma models on AI Studio don't support system_instruction — fold it into the user turn.
    if is_gemma:
        combined_user_text = f"{system_instruction}\n\n{user_text}"
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": combined_user_text}]}],
            "generationConfig": generation_config,
        }
    else:
        payload = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": generation_config,
        }

    resp = post_json(
        url,
        payload,
        headers={"x-goog-api-key": api_key},
        provider="Gemini",
        timeout=timeout,
        max_retries=int(os.environ.get("GEMINI_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
    )
    return GeminiResponse(text=_extract_text(resp), raw=resp)
