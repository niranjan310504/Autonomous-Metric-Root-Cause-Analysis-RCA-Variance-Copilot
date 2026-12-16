"""Hermetic tests for Gemini resilience, error classification, and prompt bounding."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from agents import llm_adapter
from agents.gemini_errors import GeminiFailureCategory, GeminiProviderError
from agents.narrative_synthesizer import synthesize_narrative
from agents.state import Finding, RCAState


def _finding(
    segment: str,
    contribution: float,
    *,
    significant: bool,
    tier: str,
) -> Finding:
    return Finding(
        dimension="device",
        segment=segment,
        contribution=contribution,
        p_value=0.001 if significant else 0.9,
        is_statistically_significant=significant,
        confidence_tier=(
            "high" if tier == "high" else ("moderate" if tier == "moderate" else "noise")
        ),
        evidence="test evidence",
    )


def test_adapter_configures_retry_generation_config_and_closes_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    class FakeHttpRetryOptions:
        def __init__(self, attempts: int) -> None:
            recorded["retry_attempts"] = attempts

    class FakeHttpOptions:
        def __init__(self, timeout: int, retry_options: object = None) -> None:
            recorded["timeout"] = timeout
            recorded["has_retry_options"] = retry_options is not None

    class FakeAFC:
        def __init__(self, disable: bool) -> None:
            recorded["afc_disable"] = disable

    class FakeConfig:
        def __init__(self, **kwargs: object) -> None:
            recorded["config_kwargs"] = kwargs

    class FakeModels:
        def generate_content(self, **kwargs: object) -> SimpleNamespace:
            recorded["call_kwargs"] = kwargs
            return SimpleNamespace(text="Concise executive summary.")

    class FakeClient:
        def __init__(self, api_key: str, http_options: object) -> None:
            recorded["api_key"] = api_key
            recorded["http_options"] = http_options
            self.models = FakeModels()

        def close(self) -> None:
            recorded["closed"] = True

    fake_types = SimpleNamespace(
        HttpOptions=FakeHttpOptions,
        HttpRetryOptions=FakeHttpRetryOptions,
        GenerateContentConfig=FakeConfig,
        AutomaticFunctionCallingConfig=FakeAFC,
    )
    monkeypatch.setitem(
        sys.modules,
        "google.genai",
        SimpleNamespace(Client=FakeClient, types=fake_types),
    )
    monkeypatch.setenv("GEMINI_MODEL", "   ")

    text = llm_adapter._generate_with_gemini("prompt", "test-only-key")

    assert text == "Concise executive summary."
    assert recorded["retry_attempts"] == 3
    assert recorded["afc_disable"] is True
    assert recorded["closed"] is True
    call_kwargs = recorded["call_kwargs"]
    assert isinstance(call_kwargs, dict)
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"


def test_blank_api_key_is_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "   ")

    result = llm_adapter.generate_narrative_result("conversion_rate", [], [])

    assert result.source == "deterministic_fallback"
    assert result.provider_error is not None
    assert "missing" in result.provider_error


@pytest.mark.parametrize(
    ("exc_factory", "expected_category", "expected_snippet"),
    [
        (
            lambda: type(
                "APIError", (Exception,), {"code": 400, "message": "API key not valid."}
            )(),
            GeminiFailureCategory.AUTHENTICATION,
            "authentication failed",
        ),
        (
            lambda: type(
                "ServerError",
                (Exception,),
                {"code": 504, "status": "DEADLINE_EXCEEDED", "message": "Deadline expired"},
            )(),
            GeminiFailureCategory.TIMEOUT,
            "timed out",
        ),
        (
            lambda: type(
                "ServerError",
                (Exception,),
                {"code": 503, "status": "UNAVAILABLE", "message": "Model overloaded"},
            )(),
            GeminiFailureCategory.PROVIDER,
            "overloaded or unavailable",
        ),
        (
            lambda: type("RemoteProtocolError", (Exception,), {})("peer closed connection"),
            GeminiFailureCategory.NETWORK,
            "network error",
        ),
        (
            lambda: ValueError("Gemini returned an empty narrative"),
            GeminiFailureCategory.PROVIDER,
            "empty narrative",
        ),
    ],
)
def test_error_classification_covers_real_sdk_failures(
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: object,
    expected_category: GeminiFailureCategory,
    expected_snippet: str,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")

    def failing(prompt: str, api_key: str) -> str:
        assert callable(exc_factory)
        raise exc_factory()

    monkeypatch.setattr(llm_adapter, "_generate_with_gemini", failing)

    with pytest.raises(GeminiProviderError, match=expected_snippet) as exc_info:
        llm_adapter.generate_narrative_result(
            "conversion_rate", [], [], require_gemini=True
        )
    assert exc_info.value.category == expected_category


def test_fallback_prefers_significant_non_noise_finding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    findings = [
        _finding("tiny_noisy", -0.25, significant=False, tier="noise").model_dump(),
        _finding("ios", -0.10, significant=True, tier="high").model_dump(),
    ]

    narrative = llm_adapter.generate_actionable_narrative("conversion_rate", findings, [])

    assert "device=ios" in narrative
    assert "tiny_noisy" not in narrative


def test_synthesizer_filters_noise_and_caps_prompt_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")

    def fake_generate_result(
        metric_name: str,
        findings: list[dict[str, object]],
        subgroups: list[dict[str, object]],
    ) -> llm_adapter.NarrativeResult:
        captured["metric_name"] = metric_name
        captured["findings"] = findings
        captured["subgroups"] = subgroups
        return llm_adapter.NarrativeResult(narrative="[Gemini] Done.", source="gemini")

    monkeypatch.setattr(
        "agents.narrative_synthesizer.generate_narrative_result",
        fake_generate_result,
    )
    state = RCAState(
        baseline=[],
        current=[],
        findings=[
            _finding("noise_top", -0.50, significant=False, tier="noise"),
            *[_finding(f"sig_{i}", -0.05, significant=True, tier="high") for i in range(20)],
        ],
        subgroups=[{"rule": f"r_{i}"} for i in range(15)],
    )

    updated = synthesize_narrative(state)

    assert updated.narrative == "[Gemini] Done."
    sent_findings = captured["findings"]
    sent_subgroups = captured["subgroups"]
    assert isinstance(sent_findings, list)
    assert isinstance(sent_subgroups, list)
    assert len(sent_findings) == 15
    assert all(item["segment"] != "noise_top" for item in sent_findings)
    assert len(sent_subgroups) == 10
