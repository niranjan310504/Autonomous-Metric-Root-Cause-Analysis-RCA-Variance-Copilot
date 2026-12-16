"""Safe failure categorization for Gemini narrative calls."""

from __future__ import annotations

from enum import StrEnum

_AUTH_PHRASES = ("unauthenticated", "unauthorized", "invalid api key", "api key not valid")
_QUOTA_PHRASES = ("quota", "rate limit", "resource exhausted", "resource_exhausted")
_NETWORK_TERMS = (
    "requesterror",
    "connection",
    "connect",
    "network",
    "protocol",
    "proxy",
    "ssl",
)


class GeminiFailureCategory(StrEnum):
    """Safe categories for failures reaching Gemini."""

    CONFIGURATION = "configuration"
    TIMEOUT = "timeout"
    AUTHENTICATION = "authentication"
    MODEL_API = "model/API"
    QUOTA = "quota"
    NETWORK = "network"
    PROVIDER = "provider"


class GeminiProviderError(RuntimeError):
    """Raised when strict Gemini verification cannot reach the provider."""

    def __init__(self, message: str, category: GeminiFailureCategory) -> None:
        super().__init__(message)
        self.category = category


def classify_provider_error(
    exc: Exception,
    timeout_ms: int,
) -> tuple[GeminiFailureCategory, str]:
    """Convert SDK and transport exceptions into safe user-facing diagnostics."""
    exc_name = type(exc).__name__.lower()
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "") or "").lower()
    msg = str(getattr(exc, "message", "") or exc).lower()
    if (
        isinstance(exc, TimeoutError)
        or code in (408, 504)
        or any(term in status or term in msg for term in ("deadline", "timed out"))
        or "timeout" in exc_name
    ):
        return (
            GeminiFailureCategory.TIMEOUT,
            f"Gemini request timed out after {timeout_ms} ms",
        )
    if (
        code in (401, 403)
        or (code == 400 and "api key" in msg)
        or any(phrase in msg for phrase in _AUTH_PHRASES)
    ):
        return (
            GeminiFailureCategory.AUTHENTICATION,
            "Gemini authentication failed; verify GEMINI_API_KEY",
        )
    if code == 429 or any(phrase in msg for phrase in _QUOTA_PHRASES):
        return GeminiFailureCategory.QUOTA, "Gemini quota or rate limit was exceeded"
    if (
        code == 404
        or "not found" in msg
        or ("model" in msg and any(w in msg for w in ("invalid", "required", "supported")))
        or (code == 400 and "invalid" in status)
    ):
        detail = (
            "Gemini model or API endpoint was not found"
            if code == 404 or "not found" in msg
            else "Gemini rejected the model or request configuration"
        )
        return GeminiFailureCategory.MODEL_API, detail
    if any(term in exc_name for term in _NETWORK_TERMS):
        return GeminiFailureCategory.NETWORK, "A network error prevented contact with Gemini"
    if code in (500, 502, 503) or "unavailable" in status or "overloaded" in msg:
        return (
            GeminiFailureCategory.PROVIDER,
            "Gemini service is temporarily overloaded or unavailable",
        )
    if "empty narrative" in msg:
        return GeminiFailureCategory.PROVIDER, "Gemini returned an empty narrative"
    return (
        GeminiFailureCategory.PROVIDER,
        "Gemini narrative generation failed: unexpected provider error",
    )
