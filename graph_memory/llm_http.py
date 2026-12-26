"""Shared JSON-over-HTTP transport for the LLM clients: timeouts, retries and typed errors."""

from __future__ import annotations

import json
import logging
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 60.0
DEFAULT_MAX_RETRIES = 3
_MAX_SLEEP = 60.0
_RETRY_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_RETRY_IN_RE = re.compile(r"retry in\s+([0-9.]+)s", re.IGNORECASE)


class LLMError(RuntimeError):
    """Base class for all provider failures."""


class MissingAPIKeyError(LLMError):
    """No API key was configured."""


class LLMHTTPError(LLMError):
    """The provider answered with an HTTP error."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class RateLimitError(LLMHTTPError):
    """HTTP 429 persisted after all retries."""


class LLMConnectionError(LLMError):
    """The provider could not be reached or timed out."""


class LLMResponseError(LLMError):
    """The provider answered with something that is not a usable response."""


def _retry_delay(attempt: int, retry_after: Optional[str], body: str) -> float:
    """Honour ``Retry-After`` or "retry in Ns", else back off exponentially with jitter."""
    hint = _RETRY_IN_RE.search(body)
    for candidate in (retry_after, hint.group(1) if hint else None):
        try:
            if candidate is not None:
                return min(max(float(candidate), 0.0) + 0.25, _MAX_SLEEP)
        except ValueError:
            continue
    return min(2.0 ** (attempt - 1) + random.uniform(0, 0.5), _MAX_SLEEP)


def post_json(
    url: str,
    payload: Dict[str, Any],
    *,
    headers: Dict[str, str],
    provider: str,
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Dict[str, Any]:
    """POST ``payload`` and return the decoded JSON object.

    Rate limits, transient server errors, connection errors and timeouts are retried up to
    ``max_retries`` times. Request bodies are never logged because they contain user data.
    """
    parts = urlsplit(url)
    if parts.scheme != "https" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(f"Refusing to send credentials to a non-HTTPS URL: {parts.scheme}://{parts.hostname}")
    data = json.dumps(payload).encode("utf-8")
    all_headers = {"Content-Type": "application/json", **headers}

    attempt = 0
    while True:
        attempt += 1
        req = urllib.request.Request(url=url, data=data, method="POST", headers=all_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read().decode("utf-8")
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code not in _RETRY_STATUS or attempt > max_retries:
                kind = RateLimitError if e.code == 429 else LLMHTTPError
                raise kind(f"{provider} HTTP {e.code}: {err_body[:500]}", e.code) from e
            delay = _retry_delay(attempt, e.headers.get("Retry-After") if e.headers else None, err_body)
            reason = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt > max_retries:
                raise LLMConnectionError(f"{provider} connection error: {e}") from e
            delay, reason = _retry_delay(attempt, None, ""), type(e).__name__
        logger.info("%s request failed (%s), retry %d/%d in %.1fs", provider, reason, attempt, max_retries, delay)
        time.sleep(delay)

    try:
        resp = json.loads(body)
    except json.JSONDecodeError as e:
        raise LLMResponseError(f"{provider} returned invalid JSON") from e
    if not isinstance(resp, dict):
        raise LLMResponseError(f"{provider} returned {type(resp).__name__} instead of an object")
    return resp
