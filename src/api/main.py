"""FastAPI service exposing deterministic RCA and variance analysis."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agents.state import RCAState  # noqa: E402
from api.schemas import (  # noqa: E402
    AggregateAnalysisRequest as AggregateAnalysisRequest,
)
from api.schemas import (  # noqa: E402
    AnalysisResponse as AnalysisResponse,
)
from api.schemas import (  # noqa: E402
    HealthResponse as HealthResponse,
)
from api.schemas import (  # noqa: E402
    SegmentRecord as SegmentRecord,
)
from api.schemas import (  # noqa: E402
    SubgroupResult as SubgroupResult,
)
from api.schemas import (  # noqa: E402
    TimeseriesAnalysisRequest as TimeseriesAnalysisRequest,
)
from api.schemas import (  # noqa: E402
    TimeseriesRecord as TimeseriesRecord,
)
from graph import run_analysis, run_timeseries_analysis  # noqa: E402

_LOGGER = logging.getLogger(__name__)
_SENSITIVE_ENV_VARS = ("GEMINI_API_KEY", "OPENAI_API_KEY", "SLACK_WEBHOOK_URL")


def _records_to_dataframe(records: Sequence[SegmentRecord]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in records:
        row: dict[str, object] = {
            **record.dimensions,
            "visits": record.visits,
            "conversions": record.conversions,
        }
        if isinstance(record, TimeseriesRecord):
            row["timestamp"] = record.timestamp
        rows.append(row)
    return pd.DataFrame(rows)


def _sanitize_error_detail(exc: Exception) -> str:
    """Format an input or domain error without leaking secrets or tracebacks."""
    if isinstance(exc, KeyError):
        detail = f"Missing required field: {exc.args[0]}" if exc.args else "Missing required field"
    else:
        detail = str(exc).strip() or "Invalid analysis request"
    for env_var in _SENSITIVE_ENV_VARS:
        secret = (os.getenv(env_var) or "").strip()
        if secret:
            detail = detail.replace(secret, "[REDACTED]")
    return " ".join(detail.splitlines())[:300]


def _build_analysis_response(state: RCAState) -> AnalysisResponse:
    return AnalysisResponse(
        findings=state.findings,
        subgroups=[SubgroupResult.model_validate(item) for item in state.subgroups],
        narrative=state.narrative,
        narrative_source=state.narrative_source,
        trace=state.trace,
    )


def _run_guarded_analysis(action: Callable[[], RCAState]) -> AnalysisResponse:
    try:
        state = action()
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=_sanitize_error_detail(exc)) from None
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=_sanitize_error_detail(exc)) from None
    except Exception as exc:
        _LOGGER.error("Unexpected error while executing RCA analysis (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Internal analysis error") from None
    return _build_analysis_response(state)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Autonomous Metric RCA & Variance Copilot API",
        version="0.1.0",
        description=(
            "Deterministic Kitsberger variance decomposition, Benjamini-Hochberg FDR "
            "significance testing, decision-tree subgroup mining, and executive narrative "
            "synthesis."
        ),
    )

    @application.exception_handler(Exception)
    def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        _LOGGER.error("Unhandled API exception (%s)", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @application.get("/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        """Return service readiness status."""
        return HealthResponse()

    @application.post(
        "/analyze/aggregate",
        response_model=AnalysisResponse,
        tags=["analysis"],
    )
    def analyze_aggregate(payload: AggregateAnalysisRequest) -> AnalysisResponse:
        """Run deterministic RCA across baseline and current segment aggregates."""
        baseline_df = _records_to_dataframe(payload.baseline)
        current_df = _records_to_dataframe(payload.current)
        return _run_guarded_analysis(lambda: run_analysis(baseline_df, current_df))

    @application.post(
        "/analyze/timeseries",
        response_model=AnalysisResponse,
        tags=["analysis"],
    )
    def analyze_timeseries(payload: TimeseriesAnalysisRequest) -> AnalysisResponse:
        """Slice timestamped records into WoW or YoY windows and run RCA."""
        timeseries_df = _records_to_dataframe(payload.records)
        return _run_guarded_analysis(
            lambda: run_timeseries_analysis(timeseries_df, mode=payload.mode)[0]
        )

    return application


app = create_app()
