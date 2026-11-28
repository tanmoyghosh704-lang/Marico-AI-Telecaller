"""Rate-limit-safe wrapper around chat.completions.

Sarvam (like every hosted LLM) answers HTTP 429 when requests arrive too fast. Live calls make one
request at a time and rarely hit it, but the scenario suite makes hundreds in a few minutes. This module
(1) retries 429 / timeouts / 5xx with exponential back-off, honouring a Retry-After header, and
(2) optionally spaces requests out (set_min_interval) for batch runs.
"""
from __future__ import annotations

import os
import random
import threading
import time

import openai

MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "6"))
_lock = threading.Lock()
_last_call = 0.0
_min_interval = float(os.getenv("LLM_MIN_INTERVAL", "0"))

_RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


def set_min_interval(seconds: float) -> None:
    """Minimum gap between two LLM requests (0 = no pacing). Used by the batch scenario runner."""
    global _min_interval
    _min_interval = max(0.0, seconds)


def _pace() -> None:
    global _last_call
    if _min_interval <= 0:
        return
    with _lock:
        wait = _last_call + _min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _retry_after(exc: Exception) -> float | None:
    try:
        v = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return float(v) if v else None
    except Exception:
        return None


def chat(client, **kwargs):
    """client.chat.completions.create(**kwargs) with pacing and retries."""
    delay = 4.0
    for attempt in range(MAX_RETRIES + 1):
        _pace()
        try:
            return client.chat.completions.create(**kwargs)
        except _RETRYABLE as e:
            if "insufficient" in str(e).lower() or attempt == MAX_RETRIES:
                raise  # out of credits is not a rate limit: retrying cannot help
            wait = _retry_after(e) or delay
            wait = min(wait, 90) + random.uniform(0, 1.5)
            print(f"   (LLM busy: {type(e).__name__}; retrying in {wait:.0f}s, attempt {attempt + 1}/{MAX_RETRIES})", flush=True)
            time.sleep(wait)
            delay = min(delay * 2, 60)
