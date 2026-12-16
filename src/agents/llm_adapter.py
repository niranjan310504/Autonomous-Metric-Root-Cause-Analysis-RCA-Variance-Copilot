"""Optional Gemini narrative generation with a deterministic fallback."""

from __future__ import annotations

import importlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from agents.gemini_errors import (
    GeminiFailureCategory,
    GeminiProviderError,
)
from agents.gemini_errors import (
    classify_provider_error as _classify_provider_error,
)

_DEFAULT_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_TIMEOUT_MS = 120_000
_DEFAULT_RETRY_ATTEMPTS = 3
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_LOGGER = logging.getLogger(__name__)

load_dotenv(dotenv_path=_ENV_PATH) if _ENV_PATH.is_file() else load_dotenv()

__all__ = [
    "GeminiFailureCategory",
    "GeminiProviderError",
    "NarrativeResult",
    "generate_actionable_narrative",
    "generate_narrative_result",
]


@dataclass(frozen=True)
class NarrativeResult:
    """Narrative text plus safe provider/fallback status for the UI."""

    narrative: str
    source: Literal["gemini", "deterministic_fallback"]
    provider_error: str | None = None


def _fallback_narrative(metric_name: str, findings: Sequence[Mapping[str, object]]) -> str:
    """Build a stable narrative when Gemini is unavailable."""
    top = next(
        (
            finding
            for finding in findings
            if finding.get("is_statistically_significant") is True
            and finding.get("confidence_tier") != "noise"
        ),
        findings[0] if findings else None,
    )
    if top is None:
        return (
            "[Deterministic fallback] No major driver was identified for "
            f"{metric_name}. Recommended next step: validate data freshness and coverage."
        )
    dimension = str(top.get("dimension", "unknown dimension"))
    segment = str(top.get("segment", "unknown segment"))
    evidence = str(top.get("evidence", "no additional evidence"))
    contribution = top.get("contribution")
    contribution_text = (
        f" with an estimated contribution of {float(contribution):+.2%}"
        if isinstance(contribution, (int, float))
        else ""
    )
    return (
        f"[Deterministic fallback] {metric_name} changed from the baseline to the current period. "
        f"The strongest observed driver is {dimension}={segment}{contribution_text}; {evidence}. "
        f"Recommended next step: investigate the {dimension}={segment} segment and "
        "validate its upstream data."
    )


def _fallback_result(
    metric_name: str,
    findings: Sequence[Mapping[str, object]],
    error: str,
) -> NarrativeResult:
    return NarrativeResult(
        narrative=_fallback_narrative(metric_name, findings),
        source="deterministic_fallback",
        provider_error=error,
    )


def _build_prompt(
    metric_name: str,
    findings: Sequence[Mapping[str, object]],
    subgroups: Sequence[Mapping[str, object]],
) -> str:
    """Build an evidence-only prompt for executive narrative synthesis."""
    evidence = {"metric_name": metric_name, "findings": findings, "subgroups": subgroups}
    return (
        "You are an executive analytics narrator. Use only the validated evidence below. "
        "Do not calculate, revise, or infer metric values or attribution. Write a concise "
        "C-suite summary followed by 1-3 actionable diagnostic next steps. Mention the "
        "strongest driver and distinguish rate, mix, and interaction evidence when present. "
        "Return plain text only.\n\n"
        f"Validated evidence:\n{json.dumps(evidence, sort_keys=True, default=str)}"
    )


def _timeout_ms() -> int:
    """Read and validate the provider timeout without exposing credentials."""
    raw_timeout = os.getenv("GEMINI_TIMEOUT_MS")
    if raw_timeout is None or not raw_timeout.strip():
        return _DEFAULT_TIMEOUT_MS
    try:
        timeout_ms = int(raw_timeout)
    except ValueError as exc:
        raise GeminiProviderError(
            "GEMINI_TIMEOUT_MS must be a positive integer in milliseconds",
            GeminiFailureCategory.CONFIGURATION,
        ) from exc
    if timeout_ms <= 0:
        raise GeminiProviderError(
            "GEMINI_TIMEOUT_MS must be a positive integer in milliseconds",
            GeminiFailureCategory.CONFIGURATION,
        )
    return timeout_ms


def _generate_with_gemini(prompt: str, api_key: str) -> str:
    """Call Gemini's standard content-generation API."""
    timeout_ms = _timeout_ms()
    genai: Any = importlib.import_module("google.genai")
    genai_types: Any = getattr(genai, "types", None)
    if genai_types is None:
        genai_types = importlib.import_module("google.genai.types")
    retry_cls = getattr(genai_types, "HttpRetryOptions", None)
    http_options = (
        genai_types.HttpOptions(
            timeout=timeout_ms,
            retry_options=retry_cls(attempts=_DEFAULT_RETRY_ATTEMPTS),
        )
        if retry_cls is not None
        else genai_types.HttpOptions(timeout=timeout_ms)
    )
    client: Any = genai.Client(api_key=api_key, http_options=http_options)
    call_kwargs: dict[str, Any] = {"contents": prompt}
    config_cls = getattr(genai_types, "GenerateContentConfig", None)
    if config_cls is not None:
        cfg: dict[str, Any] = {"temperature": 0.2}
        afc_cls = getattr(genai_types, "AutomaticFunctionCallingConfig", None)
        if afc_cls is not None:
            cfg["automatic_function_calling"] = afc_cls(disable=True)
        call_kwargs["config"] = config_cls(**cfg)
    model = (os.getenv("GEMINI_MODEL") or "").strip() or _DEFAULT_MODEL
    try:
        try:
            response: Any = client.models.generate_content(model=model, **call_kwargs)
        except Exception as exc:
            if getattr(exc, "code", None) != 404 or model == _DEFAULT_MODEL:
                raise
            _LOGGER.warning(
                "Configured Gemini model %s was not found; retrying with %s",
                model,
                _DEFAULT_MODEL,
            )
            response = client.models.generate_content(model=_DEFAULT_MODEL, **call_kwargs)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        candidates = getattr(response, "candidates", None) or []
        reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        _LOGGER.warning("Gemini returned an empty narrative (finish_reason=%s)", reason)
        raise ValueError("Gemini returned an empty narrative")
    return text.strip()


def generate_narrative_result(
    metric_name: str,
    findings: Sequence[Mapping[str, object]],
    subgroups: Sequence[Mapping[str, object]],
    *,
    require_gemini: bool = False,
) -> NarrativeResult:
    """Generate a narrative and retain a safe provider status for callers."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        error = "Gemini authentication is not configured: GEMINI_API_KEY is missing"
        if require_gemini:
            raise GeminiProviderError(error, GeminiFailureCategory.CONFIGURATION)
        return _fallback_result(metric_name, findings, error)
    timeout_ms = _DEFAULT_TIMEOUT_MS
    try:
        timeout_ms = _timeout_ms()
        narrative = _generate_with_gemini(_build_prompt(metric_name, findings, subgroups), api_key)
    except GeminiProviderError as exc:
        if require_gemini:
            raise
        return _fallback_result(metric_name, findings, str(exc))
    except Exception as exc:
        category, error = _classify_provider_error(exc, timeout_ms)
        _LOGGER.warning("Gemini narrative generation failed (%s): %s", category, error)
        if require_gemini:
            raise GeminiProviderError(error, category) from exc
        return _fallback_result(metric_name, findings, error)
    return NarrativeResult(narrative=f"[Gemini] {narrative}", source="gemini")


def generate_actionable_narrative(
    metric_name: str,
    findings: Sequence[Mapping[str, object]],
    subgroups: Sequence[Mapping[str, object]],
    *,
    require_gemini: bool = False,
) -> str:
    """Generate an evidence-grounded narrative or return a deterministic fallback."""
    return generate_narrative_result(
        metric_name, findings, subgroups, require_gemini=require_gemini
    ).narrative
