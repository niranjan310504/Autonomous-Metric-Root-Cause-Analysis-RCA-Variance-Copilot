"""Strict Pydantic v2 schemas and safe path validators for the RCA MCP server."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agents.state import Finding
from api.schemas import SubgroupResult
from db.sql_guardrails import validate_simple_identifier

CSV_EXTENSIONS = frozenset({".csv"})
SQLITE_EXTENSIONS = frozenset({".db", ".sqlite", ".sqlite3"})
_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]{1,}:")
_SENSITIVE_ENV_VARS = ("GEMINI_API_KEY", "OPENAI_API_KEY", "SLACK_WEBHOOK_URL")


def sanitize_mcp_error(exc: Exception) -> str:
    """Format an anticipated MCP error without leaking secrets or stack traces."""

    if isinstance(exc, KeyError) and exc.args:
        detail = f"Missing required column: {exc.args[0]}"
    else:
        detail = str(exc).strip() or "Invalid MCP tool request"
    for env_var in _SENSITIVE_ENV_VARS:
        secret = (os.getenv(env_var) or "").strip()
        if secret:
            detail = detail.replace(secret, "[REDACTED]")
    return " ".join(detail.splitlines())[:300]


def validate_file_path_syntax(raw_path: str, *, allowed_extensions: frozenset[str]) -> str:
    """Reject blank paths, null bytes, URI schemes, traversal segments, and bad suffixes."""

    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("file path must not be blank")
    if "\x00" in cleaned:
        raise ValueError("file path must not contain null bytes")
    if _URI_SCHEME_RE.match(cleaned):
        raise ValueError("remote URIs are not allowed; provide a local file path")
    if ".." in cleaned.replace("\\", "/").split("/") or ".." in Path(cleaned).parts:
        raise ValueError("path traversal ('..') is not allowed")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in allowed_extensions:
        expected = ", ".join(sorted(allowed_extensions))
        raise ValueError(f"unsupported file extension '{suffix}'; expected one of: {expected}")
    return cleaned


def resolve_existing_file(
    cleaned_path: str,
    *,
    allowed_extensions: frozenset[str],
    allowed_root: Path | None = None,
    max_bytes: int | None = None,
) -> Path:
    """Resolve a validated path and verify root containment, file type, and size bounds."""

    env_root = (os.getenv("RCA_MCP_ALLOWED_ROOT") or "").strip()
    effective_root = (
        allowed_root if allowed_root is not None else (Path(env_root) if env_root else None)
    )
    candidate = Path(cleaned_path)
    if effective_root is not None:
        resolved_root = effective_root.resolve()
        target = candidate if candidate.is_absolute() else resolved_root / candidate
        resolved = target.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise ToolError("file path escapes the configured allowed root directory")
    else:
        resolved = candidate.resolve()
    if resolved.suffix.lower() not in allowed_extensions:
        raise ToolError("resolved file target does not have an allowed extension")
    if not resolved.exists() or not resolved.is_file():
        raise ToolError(f"file not found: {candidate.name}")
    if max_bytes is not None and resolved.stat().st_size > max_bytes:
        raise ToolError("CSV file exceeds the maximum supported size")
    return resolved


class AnalyzeMetricCsvInput(ArgModelBase):
    """Strict Pydantic v2 arguments for analyze_metric_csv."""

    model_config = ConfigDict(extra="forbid", strict=True, arbitrary_types_allowed=True)

    file_path: str = Field(min_length=1, description="Local path to a timestamped .csv file.")
    mode: Literal["wow", "yoy"] = Field(
        default="wow",
        description="Comparison mode: 'wow' (week-over-week) or 'yoy' (year-over-year).",
    )
    timestamp_col: str = Field(
        default="timestamp",
        min_length=1,
        description="Timestamp column name.",
    )

    @field_validator("file_path")
    @classmethod
    def _check_file_path(cls, value: str) -> str:
        return validate_file_path_syntax(value, allowed_extensions=CSV_EXTENSIONS)

    @field_validator("timestamp_col")
    @classmethod
    def _check_timestamp_col(cls, value: str) -> str:
        return validate_simple_identifier(value, "timestamp_col")


class InspectSqliteMetricSchemaInput(ArgModelBase):
    """Strict Pydantic v2 arguments for inspect_sqlite_metric_schema."""

    model_config = ConfigDict(extra="forbid", strict=True, arbitrary_types_allowed=True)

    db_path: str = Field(
        min_length=1,
        description="Local path to a SQLite .db, .sqlite, or .sqlite3 file.",
    )
    table_name: str = Field(min_length=1, description="Target SQLite base table name.")

    @field_validator("db_path")
    @classmethod
    def _check_db_path(cls, value: str) -> str:
        return validate_file_path_syntax(value, allowed_extensions=SQLITE_EXTENSIONS)

    @field_validator("table_name")
    @classmethod
    def _check_table_name(cls, value: str) -> str:
        return validate_simple_identifier(value, "table_name")


class ConfidenceTierCounts(BaseModel):
    """Count of findings per statistical confidence tier."""

    model_config = ConfigDict(extra="forbid")

    high: int = Field(ge=0)
    moderate: int = Field(ge=0)
    noise: int = Field(ge=0)


class AnalyzeMetricCsvOutput(BaseModel):
    """Structured JSON findings, confidence tiers, and narrative from CSV RCA."""

    model_config = ConfigDict(extra="forbid")

    file_path: str
    mode: Literal["wow", "yoy"]
    timestamp_col: str
    baseline_rows: int = Field(ge=0)
    current_rows: int = Field(ge=0)
    baseline_rate: float
    current_rate: float
    rate_delta: float
    confidence_tiers: ConfidenceTierCounts
    findings: list[Finding]
    subgroups: list[SubgroupResult]
    narrative: str
    narrative_source: Literal["gemini", "deterministic_fallback"]
    trace: list[str]


class ColumnSchemaSummary(BaseModel):
    """Column type and distinct cardinality without any raw row samples."""

    model_config = ConfigDict(extra="forbid")

    name: str
    data_type: str
    cardinality: int = Field(ge=0)


class InspectSqliteMetricSchemaOutput(BaseModel):
    """Read-only SQLite table schema and column cardinalities without PII rows."""

    model_config = ConfigDict(extra="forbid")

    db_path: str
    table_name: str
    read_only: Literal[True] = True
    columns: list[ColumnSchemaSummary]
    cardinalities: dict[str, int]
    pii_rows_returned: Literal[0] = 0


def validate_csv_dataframe(frame: pd.DataFrame, timestamp_col: str) -> None:
    """Validate required CSV columns, dimensions, and non-negative numeric metric counts."""

    missing = {timestamp_col, "visits", "conversions"} - set(frame.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    dimensions = set(frame.columns) - {timestamp_col, "visits", "conversions", "period"}
    if not dimensions:
        raise ValueError("CSV must contain at least one dimension column")
    for col in ("visits", "conversions"):
        if not pd.api.types.is_numeric_dtype(frame[col]):
            raise ValueError(f"column '{col}' must be numeric")
        values = frame[col].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"column '{col}' must contain finite non-negative numbers")
    if (frame["conversions"].to_numpy(dtype=float) > frame["visits"].to_numpy(dtype=float)).any():
        raise ValueError("conversions cannot exceed visits")
