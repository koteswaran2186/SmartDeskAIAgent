"""Small bounded retry utility for transient dependency failures."""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import TypeVar

import requests
from backend.config import get_logger

logger = get_logger("retry")
T = TypeVar("T")
_RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


def is_transient_error(exc: BaseException) -> bool:
    """ Determine whether an exception represents a transient failure that may be retried. """
    logger.info("Inside of is_transient_error")
    if isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)):
        return True
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status in _RETRYABLE_HTTP:
        return True
    # LangChain/OpenAI wrappers may expose status_code directly.
    return getattr(exc, "status_code", None) in _RETRYABLE_HTTP


def retry_call(
    operation: Callable[[], T],
    *,
    name: str,
    attempts: int = 3,
    base_delay: float = 0.6,
    max_delay: float = 4.0,
    retry_if: Callable[[BaseException], bool] = is_transient_error,
) -> T:
    """Retry transient failures with exponential backoff and jitter.

    Validation/authentication/permission errors are not retried. Callers must
    not use this helper for non-idempotent ticket-creation POST requests.
    """
    logger.info("Inside of retry_call")
    attempts = max(1, min(int(attempts), 4))
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except Exception as exc:
            logger.info("Inside of retry_call exception handling")
            if attempt >= attempts or not retry_if(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay += random.uniform(0, delay * 0.25)
            retry_after = None
            response = getattr(exc, "response", None)
            if response is not None:
                retry_after = response.headers.get("Retry-After")
            try:
                if retry_after:
                    delay = min(max_delay, max(0.0, float(retry_after)))
            except (TypeError, ValueError):
                pass
            time.sleep(delay)
    raise RuntimeError(f"{name} failed after retries")


def invoke_llm_with_fallback(
    operation: Callable[[], T],
    *,
    name: str,
    fallback: T,
    attempts: int = 3,
) -> T:
    """Retry transient LLM failures, then return a safe caller-defined fallback.

    Use only for read-only model inference. Never wrap Jira create/submit actions
    because retrying a non-idempotent action can create duplicate tickets.
    """
    try:
        return retry_call(operation, name=name, attempts=attempts)
    except Exception:
        logger.exception("%s failed; using configured safe fallback", name)
        return fallback
