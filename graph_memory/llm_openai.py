"""Minimal standard-library client for the OpenAI Responses API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .env import load_dotenv
from .llm_http import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT, LLMResponseError, MissingAPIKeyError, post_json

DEFAULT_BASE_URL = "https://api.openai.com/v1"


@dataclass
class OpenAIResponse:
    text: str
    response_id: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None


def _extract_text(resp: Dict[str, Any]) -> str:
    """
    Responses API returns an `output` array containing message/tool items.
    We aggregate all assistant `output_text` chunks.
    """
    out = []
    for item in resp.get("output", []) or []:
        if item.get("type") != "message":
            continue
        if item.get("role") != "assistant":
            continue
        for c in item.get("content", []) or []:
            if c.get("type") == "output_text" and isinstance(c.get("text"), str):
                out.append(c["text"])
    return "".join(out).strip()


def create_response(
    *,
    instructions: str,
    user_text: str,
    model: str,
    previous_response_id: Optional[str] = None,
    temperature: float = 0.6,
    max_output_tokens: int = 500,
    store: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> OpenAIResponse:
    """Call ``POST {base_url}/responses``. Raises a subclass of ``LLMError`` on failure.

    ``previous_response_id`` only works for responses created with ``store=True``.
    Docs: https://platform.openai.com/docs/api-reference/responses
    """
    if previous_response_id and not store:
        raise ValueError("previous_response_id requires store=True")
    load_dotenv()
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY is not set.")

    base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    url = f"{base_url}/responses"

    payload: Dict[str, Any] = {
        "model": model,
        "instructions": instructions,
        "input": user_text,
        "temperature": float(temperature),
        "max_output_tokens": int(max_output_tokens),
        "store": bool(store),
    }
    if previous_response_id:
        payload["previous_response_id"] = previous_response_id

    resp = post_json(
        url,
        payload,
        headers={"Authorization": f"Bearer {api_key}"},
        provider="OpenAI",
        timeout=timeout,
        max_retries=int(os.environ.get("OPENAI_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))),
    )
    if resp.get("error"):
        raise LLMResponseError(f"OpenAI returned an error: {resp['error']}")
    return OpenAIResponse(text=_extract_text(resp), response_id=resp.get("id"), raw=resp)
