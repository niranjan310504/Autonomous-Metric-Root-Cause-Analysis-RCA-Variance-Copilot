"""Read-only Model Context Protocol (MCP) stdio server for deterministic metric RCA."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp.types import ToolAnnotations
from pydantic import BaseModel

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from api.schemas import SubgroupResult  # noqa: E402
from db.duckdb_manager import DuckDBManager  # noqa: E402
from engine.variance_waterfall import conversion_rate  # noqa: E402
from graph import run_timeseries_analysis  # noqa: E402
from mcp_schemas import (  # noqa: E402
    CSV_EXTENSIONS,
    SQLITE_EXTENSIONS,
    resolve_existing_file,
    sanitize_mcp_error,
    validate_csv_dataframe,
)
from mcp_schemas import AnalyzeMetricCsvInput as AnalyzeMetricCsvInput  # noqa: E402
from mcp_schemas import AnalyzeMetricCsvOutput as AnalyzeMetricCsvOutput  # noqa: E402
from mcp_schemas import ColumnSchemaSummary as ColumnSchemaSummary  # noqa: E402
from mcp_schemas import ConfidenceTierCounts as ConfidenceTierCounts  # noqa: E402
from mcp_schemas import (  # noqa: E402
    InspectSqliteMetricSchemaInput as InspectSqliteMetricSchemaInput,
)
from mcp_schemas import (  # noqa: E402
    InspectSqliteMetricSchemaOutput as InspectSqliteMetricSchemaOutput,
)

_MAX_CSV_BYTES = 50 * 1024 * 1024
_MAX_CARDINALITY_LIMIT = 10_000
_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def _analyze_metric_csv_impl(
    file_path: str,
    mode: Literal["wow", "yoy"] = "wow",
    timestamp_col: str = "timestamp",
    *,
    allowed_root: Path | None = None,
) -> AnalyzeMetricCsvOutput:
    params = AnalyzeMetricCsvInput(file_path=file_path, mode=mode, timestamp_col=timestamp_col)
    resolved = resolve_existing_file(
        params.file_path,
        allowed_extensions=CSV_EXTENSIONS,
        allowed_root=allowed_root,
        max_bytes=_MAX_CSV_BYTES,
    )
    try:
        frame = pd.read_csv(resolved)
        validate_csv_dataframe(frame, params.timestamp_col)
        state, baseline, current = run_timeseries_analysis(
            frame, mode=params.mode, timestamp_col=params.timestamp_col
        )
        baseline_rate = conversion_rate(baseline, "conversions", "visits")
        current_rate = conversion_rate(current, "conversions", "visits")
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        KeyError,
        ValueError,
        TypeError,
    ) as exc:
        raise ToolError(sanitize_mcp_error(exc)) from None

    tiers = ConfidenceTierCounts(
        high=sum(1 for item in state.findings if item.confidence_tier == "high"),
        moderate=sum(1 for item in state.findings if item.confidence_tier == "moderate"),
        noise=sum(1 for item in state.findings if item.confidence_tier == "noise"),
    )
    return AnalyzeMetricCsvOutput(
        file_path=str(resolved),
        mode=params.mode,
        timestamp_col=params.timestamp_col,
        baseline_rows=len(baseline),
        current_rows=len(current),
        baseline_rate=baseline_rate,
        current_rate=current_rate,
        rate_delta=current_rate - baseline_rate,
        confidence_tiers=tiers,
        findings=state.findings,
        subgroups=[SubgroupResult.model_validate(item) for item in state.subgroups],
        narrative=state.narrative,
        narrative_source=state.narrative_source,
        trace=state.trace,
    )


def _inspect_sqlite_metric_schema_impl(
    db_path: str,
    table_name: str,
    *,
    allowed_root: Path | None = None,
) -> InspectSqliteMetricSchemaOutput:
    params = InspectSqliteMetricSchemaInput(db_path=db_path, table_name=table_name)
    resolved = resolve_existing_file(
        params.db_path, allowed_extensions=SQLITE_EXTENSIONS, allowed_root=allowed_root
    )
    try:
        with DuckDBManager() as manager:
            manager.attach_database("sqlite", str(resolved), alias="remote_db")
            if params.table_name not in manager.list_tables(alias="remote_db"):
                raise ValueError(f"table '{params.table_name}' was not found in SQLite database")
            qualified_table = f"remote_db.{params.table_name}"
            raw_columns = manager.schema(qualified_table)
            column_names = [col["name"] for col in raw_columns]
            cardinalities = manager.cardinalities(
                qualified_table, column_names, limit=_MAX_CARDINALITY_LIMIT
            )
    except (ValueError, TimeoutError, KeyError, OSError) as exc:
        raise ToolError(sanitize_mcp_error(exc)) from None

    return InspectSqliteMetricSchemaOutput(
        db_path=str(resolved),
        table_name=params.table_name,
        columns=[
            ColumnSchemaSummary(
                name=col["name"], data_type=col["type"], cardinality=cardinalities[col["name"]]
            )
            for col in raw_columns
        ],
        cardinalities=cardinalities,
    )


def analyze_metric_csv(
    file_path: str,
    mode: Literal["wow", "yoy"] = "wow",
    timestamp_col: str = "timestamp",
) -> AnalyzeMetricCsvOutput:
    """Validate a local CSV path, run deterministic WoW/YoY RCA, and return structured findings."""

    return _analyze_metric_csv_impl(file_path=file_path, mode=mode, timestamp_col=timestamp_col)


def inspect_sqlite_metric_schema(
    db_path: str,
    table_name: str,
) -> InspectSqliteMetricSchemaOutput:
    """Inspect a SQLite table's columns and distinct cardinalities in read-only mode without PII."""

    return _inspect_sqlite_metric_schema_impl(db_path=db_path, table_name=table_name)


def _build_tool(
    fn: Callable[..., Any],
    *,
    name: str,
    title: str,
    description: str,
    arg_model: type[ArgModelBase],
    output_model: type[BaseModel],
) -> Tool:
    return Tool(
        fn=fn,
        name=name,
        title=title,
        description=description,
        parameters=arg_model.model_json_schema(by_alias=True),
        fn_metadata=FuncMetadata(arg_model=arg_model, output_model=output_model),
        is_async=False,
        context_kwarg=None,
        annotations=_READ_ONLY_ANNOTATIONS,
    )


def create_mcp_server(allowed_root: Path | None = None) -> MCPServer[Any]:
    """Create a configured read-only MCPServer instance (v2 successor to FastMCP)."""

    def _csv_tool(
        file_path: str, mode: Literal["wow", "yoy"] = "wow", timestamp_col: str = "timestamp"
    ) -> AnalyzeMetricCsvOutput:
        return _analyze_metric_csv_impl(
            file_path=file_path, mode=mode, timestamp_col=timestamp_col, allowed_root=allowed_root
        )

    def _sqlite_tool(db_path: str, table_name: str) -> InspectSqliteMetricSchemaOutput:
        return _inspect_sqlite_metric_schema_impl(
            db_path=db_path, table_name=table_name, allowed_root=allowed_root
        )

    return MCPServer(
        name="autonomous-metric-rca-copilot",
        title="Autonomous Metric RCA Copilot",
        instructions=(
            "Read-only deterministic metric root-cause analysis (WoW/YoY Kitsberger variance "
            "decomposition, FDR significance, and SQLite schema/cardinality inspection)."
        ),
        log_level="WARNING",
        tools=[
            _build_tool(
                _csv_tool if allowed_root is not None else analyze_metric_csv,
                name="analyze_metric_csv",
                title="Analyze Metric CSV",
                description=(
                    "Run deterministic WoW or YoY Kitsberger variance decomposition, "
                    "Benjamini-Hochberg FDR significance tiers, subgroup mining, and narrative "
                    "synthesis on a local timestamped CSV file."
                ),
                arg_model=AnalyzeMetricCsvInput,
                output_model=AnalyzeMetricCsvOutput,
            ),
            _build_tool(
                _sqlite_tool if allowed_root is not None else inspect_sqlite_metric_schema,
                name="inspect_sqlite_metric_schema",
                title="Inspect SQLite Metric Schema",
                description=(
                    "Attach a local SQLite database in read-only DuckDB mode and list table "
                    "column types and distinct cardinalities without returning raw PII rows."
                ),
                arg_model=InspectSqliteMetricSchemaInput,
                output_model=InspectSqliteMetricSchemaOutput,
            ),
        ],
    )


mcp = create_mcp_server()


def main() -> None:
    """Run the MCP server over stdio transport."""

    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
