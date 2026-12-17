"""Strict Pydantic v2 request and response schemas for the RCA REST API."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agents.state import Finding
from db.sql_guardrails import validate_simple_identifier

_RESERVED_COLUMNS = frozenset({"visits", "conversions", "timestamp", "period"})


class HealthResponse(BaseModel):
    """Health check response schema."""

    model_config = ConfigDict(extra="forbid", strict=True)

    status: Literal["ok"] = "ok"
    service: str = "autonomous-metric-rca-copilot"


class SegmentRecord(BaseModel):
    """Validated segment observation with dimensional attributes and metric counts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    dimensions: dict[str, str] = Field(min_length=1)
    visits: int = Field(ge=0)
    conversions: int = Field(ge=0)

    @field_validator("dimensions")
    @classmethod
    def _validate_dimensions(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for key, segment_value in value.items():
            safe_key = validate_simple_identifier(key, "dimension")
            if safe_key in _RESERVED_COLUMNS:
                raise ValueError(f"dimension '{safe_key}' is reserved")
            if not segment_value.strip():
                raise ValueError(f"dimension '{safe_key}' value must not be blank")
            cleaned[safe_key] = segment_value
        return cleaned

    @model_validator(mode="after")
    def _validate_counts(self) -> SegmentRecord:
        if self.conversions > self.visits:
            raise ValueError("conversions cannot exceed visits")
        return self


class TimeseriesRecord(SegmentRecord):
    """Validated timestamped segment observation for time-series RCA."""

    timestamp: datetime

    @field_validator("timestamp", mode="before")
    @classmethod
    def _parse_timestamp(cls, value: object) -> datetime:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, date):
            parsed = datetime(value.year, value.month, value.day)
        elif isinstance(value, str) and value.strip():
            try:
                parsed = datetime.fromisoformat(value.strip())
            except ValueError as exc:
                raise ValueError("timestamp must be a valid ISO-8601 datetime string") from exc
        else:
            raise ValueError("timestamp must be a valid ISO-8601 datetime string")
        return (
            parsed.astimezone(UTC).replace(tzinfo=None)
            if parsed.tzinfo is not None
            else parsed
        )


def _validate_consistent_dimensions(records: Sequence[SegmentRecord]) -> None:
    expected = frozenset(records[0].dimensions.keys())
    for index, record in enumerate(records[1:], start=1):
        if frozenset(record.dimensions.keys()) != expected:
            raise ValueError(
                f"record at index {index} must define the same dimensions as the first record"
            )


class AggregateAnalysisRequest(BaseModel):
    """Request payload for comparing baseline and current segment aggregates."""

    model_config = ConfigDict(extra="forbid", strict=True)

    baseline: list[SegmentRecord] = Field(min_length=1)
    current: list[SegmentRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_frames(self) -> AggregateAnalysisRequest:
        _validate_consistent_dimensions([*self.baseline, *self.current])
        if sum(record.visits for record in self.baseline) <= 0:
            raise ValueError("baseline total visits must be positive")
        if sum(record.visits for record in self.current) <= 0:
            raise ValueError("current total visits must be positive")
        return self


class TimeseriesAnalysisRequest(BaseModel):
    """Request payload for WoW or YoY time-series RCA."""

    model_config = ConfigDict(extra="forbid", strict=True)

    records: list[TimeseriesRecord] = Field(min_length=1)
    mode: Literal["wow", "yoy"] = "wow"

    @model_validator(mode="after")
    def _validate_records(self) -> TimeseriesAnalysisRequest:
        _validate_consistent_dimensions(self.records)
        if sum(record.visits for record in self.records) <= 0:
            raise ValueError("total visits across timeseries records must be positive")
        return self


class SubgroupResult(BaseModel):
    """Validated decision-tree subgroup rule output."""

    model_config = ConfigDict(extra="forbid", strict=True)

    rule: str
    support: int = Field(ge=0)
    conversion_rate: float
    lift_vs_overall: float


class AnalysisResponse(BaseModel):
    """Validated REST response returned by aggregate and timeseries RCA endpoints."""

    model_config = ConfigDict(extra="forbid", strict=True)

    findings: list[Finding]
    subgroups: list[SubgroupResult]
    narrative: str
    narrative_source: Literal["gemini", "deterministic_fallback"]
    trace: list[str]
