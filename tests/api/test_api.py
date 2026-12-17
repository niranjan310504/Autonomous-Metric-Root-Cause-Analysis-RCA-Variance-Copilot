"""Hermetic unit and integration tests for the FastAPI RCA service."""

from __future__ import annotations

from typing import NoReturn

import pandas as pd
import pytest
from data.generate_synthetic_data import generate_dataset, generate_timeseries_dataset
from fastapi.testclient import TestClient

from agents import llm_adapter
from api import main as api_main
from api.main import AnalysisResponse, HealthResponse, app


def _to_segment_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    dimension_cols = [
        col for col in frame.columns if col not in {"visits", "conversions", "timestamp"}
    ]
    records: list[dict[str, object]] = []
    for row in frame.to_dict("records"):
        record: dict[str, object] = {
            "dimensions": {col: str(row[col]) for col in dimension_cols},
            "visits": int(row["visits"]),
            "conversions": int(row["conversions"]),
        }
        if "timestamp" in row:
            record["timestamp"] = pd.Timestamp(row["timestamp"]).isoformat()
        records.append(record)
    return records


def _sample_aggregate_payload() -> dict[str, object]:
    baseline, current = generate_dataset()
    return {
        "baseline": _to_segment_records(baseline),
        "current": _to_segment_records(current),
    }


def _rec(
    dim: str = "device",
    val: str = "m",
    visits: object = 10,
    conversions: object = 1,
    **extra: object,
) -> dict[str, object]:
    return {"dimensions": {dim: val}, "visits": visits, "conversions": conversions, **extra}


def _agg(
    baseline: list[dict[str, object]],
    current: list[dict[str, object]] | None = None,
    **extra: object,
) -> dict[str, object]:
    return {"baseline": baseline, "current": current if current is not None else [_rec()], **extra}


def _ts(records: list[dict[str, object]], mode: str = "wow") -> dict[str, object]:
    return {"records": records, "mode": mode}


def test_health_endpoint_returns_service_status() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    parsed = HealthResponse.model_validate(response.json())
    assert parsed.status == "ok"
    assert parsed.service == "autonomous-metric-rca-copilot"


def test_analyze_aggregate_returns_validated_fallback_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)

    response = client.post("/analyze/aggregate", json=_sample_aggregate_payload())

    assert response.status_code == 200
    parsed = AnalysisResponse.model_validate(response.json())
    assert parsed.narrative_source == "deterministic_fallback"
    assert parsed.narrative.startswith("[Deterministic fallback]")
    assert parsed.findings
    assert parsed.subgroups
    assert parsed.trace == [
        "schema_inspector",
        "hypothesis_generator",
        "sql_investigator",
        "narrative_synthesizer",
    ]
    assert all(
        finding.rate_effect + finding.mix_effect + finding.interaction_effect
        == pytest.approx(finding.contribution)
        for finding in parsed.findings
    )


def test_analyze_aggregate_uses_mocked_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.setattr(
        llm_adapter,
        "_generate_with_gemini",
        lambda prompt, api_key: "Mocked executive summary.",
    )
    client = TestClient(app)

    response = client.post("/analyze/aggregate", json=_sample_aggregate_payload())

    assert response.status_code == 200
    parsed = AnalysisResponse.model_validate(response.json())
    assert parsed.narrative_source == "gemini"
    assert parsed.narrative == "[Gemini] Mocked executive summary."


def test_analyze_timeseries_wow_and_yoy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)

    wow_frame = generate_timeseries_dataset(days=20)
    wow_response = client.post(
        "/analyze/timeseries",
        json={"records": _to_segment_records(wow_frame), "mode": "wow"},
    )
    assert wow_response.status_code == 200
    wow_parsed = AnalysisResponse.model_validate(wow_response.json())
    assert wow_parsed.findings
    assert wow_parsed.narrative_source == "deterministic_fallback"

    yoy_records = [
        _rec("device", "mobile", 200, 40, timestamp="2024-05-01T00:00:00Z"),
        _rec("device", "desktop", 200, 40, timestamp="2024-05-01T00:00:00Z"),
        _rec("device", "mobile", 200, 10, timestamp="2025-06-01T00:00:00Z"),
        _rec("device", "desktop", 200, 40, timestamp="2025-06-01T00:00:00Z"),
    ]
    yoy_response = client.post(
        "/analyze/timeseries",
        json={"records": yoy_records, "mode": "yoy"},
    )
    assert yoy_response.status_code == 200
    yoy_parsed = AnalysisResponse.model_validate(yoy_response.json())
    assert any(finding.segment == "mobile" for finding in yoy_parsed.findings)


def test_analyze_timeseries_returns_400_on_insufficient_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)
    short_frame = generate_timeseries_dataset(days=20)

    response = client.post(
        "/analyze/timeseries",
        json={"records": _to_segment_records(short_frame), "mode": "yoy"},
    )

    assert response.status_code == 400
    assert "two non-empty comparison windows" in response.json()["detail"]


def test_analyze_timeseries_returns_400_on_zero_window_visits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)

    response = client.post(
        "/analyze/timeseries",
        json=_ts(
            [
                _rec("device", "mobile", 0, 0, timestamp="2026-01-01"),
                _rec("device", "mobile", 50, 5, timestamp="2026-01-12"),
                _rec("device", "desktop", 50, 10, timestamp="2026-01-12"),
            ],
            mode="wow",
        ),
    )

    assert response.status_code == 400
    assert "positive" in response.json()["detail"]


@pytest.mark.parametrize(
    ("endpoint", "payload"),
    [
        ("/analyze/aggregate", _agg([_rec()], extra=1)),
        ("/analyze/aggregate", _agg([_rec(extra=1)])),
        ("/analyze/aggregate", _agg([])),
        ("/analyze/aggregate", _agg([_rec(visits="10")])),
        ("/analyze/aggregate", _agg([_rec(visits=True)])),
        ("/analyze/aggregate", _agg([_rec(visits=10, conversions=11)])),
        ("/analyze/aggregate", _agg([_rec("device; DROP")], [_rec("device; DROP")])),
        ("/analyze/aggregate", _agg([_rec("visits")], [_rec("visits")])),
        ("/analyze/aggregate", _agg([_rec("device", "  ")], [_rec("device", "m")])),
        ("/analyze/aggregate", _agg([_rec("device")], [_rec("channel")])),
        ("/analyze/aggregate", _agg([_rec(visits=0, conversions=0)])),
        ("/analyze/timeseries", _ts([_rec(timestamp="2026-01-01")], mode="daily")),
        ("/analyze/timeseries", _ts([_rec(timestamp=1700000000)], mode="wow")),
        ("/analyze/timeseries", _ts([_rec(timestamp="bad-ts")], mode="wow")),
    ],
)
def test_endpoints_reject_invalid_payloads_with_422(
    endpoint: str,
    payload: dict[str, object],
) -> None:
    client = TestClient(app)

    response = client.post(endpoint, json=payload)

    assert response.status_code == 422


def test_errors_scrub_api_keys_and_never_leak_tracebacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-secret-api-key-12345"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    def raise_domain_error(_baseline: pd.DataFrame, _current: pd.DataFrame) -> NoReturn:
        raise ValueError(f"bad metric slice using {secret}\nTraceback (most recent call last):")

    monkeypatch.setattr(api_main, "run_analysis", raise_domain_error)
    client = TestClient(app, raise_server_exceptions=False)

    bad_request_response = client.post("/analyze/aggregate", json=_sample_aggregate_payload())
    assert bad_request_response.status_code == 400
    assert secret not in bad_request_response.text
    assert "[REDACTED]" in bad_request_response.json()["detail"]
    assert "\n" not in bad_request_response.json()["detail"]

    def raise_unexpected(_df: pd.DataFrame, mode: str = "wow") -> NoReturn:
        del mode
        raise RuntimeError(f"unexpected crash with {secret}")

    monkeypatch.setattr(api_main, "run_timeseries_analysis", raise_unexpected)
    server_error_response = client.post(
        "/analyze/timeseries",
        json=_ts([_rec("device", "mobile", timestamp="2026-01-01")], mode="wow"),
    )
    assert server_error_response.status_code == 500
    assert server_error_response.json() == {"detail": "Internal analysis error"}
    assert secret not in server_error_response.text
    assert "Traceback" not in server_error_response.text
