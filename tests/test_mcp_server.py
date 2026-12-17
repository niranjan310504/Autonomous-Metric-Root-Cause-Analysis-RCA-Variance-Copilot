"""Hermetic unit and protocol tests for the read-only RCA MCP server."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import anyio
import pandas as pd
import pytest
from mcp.client.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, ListToolsResult, TextContent

import mcp_server
from agents import llm_adapter
from mcp_server import (
    AnalyzeMetricCsvOutput,
    InspectSqliteMetricSchemaOutput,
    create_mcp_server,
    mcp,
)

_CSV_TOOL, _SQLITE_TOOL = "analyze_metric_csv", "inspect_sqlite_metric_schema"


def _list_tools(server: MCPServer[Any]) -> ListToolsResult:
    async def _run() -> ListToolsResult:
        async with Client(server) as client:
            return await client.list_tools()
    return anyio.run(_run)


def _call(server: MCPServer[Any], name: str, args: dict[str, Any]) -> CallToolResult:
    async def _run() -> CallToolResult:
        async with Client(server) as client:
            return await client.call_tool(name, args)
    return anyio.run(_run)


def _text(result: CallToolResult) -> str:
    assert result.content and isinstance(result.content[0], TextContent)
    return result.content[0].text


def _write_csv(path: Path, ts_col: str = "timestamp") -> Path:
    sched = [("2026-01-01", "direct", 150, 150), ("2026-01-04", "partner", 140, 150),
             ("2026-01-12", "direct", 50, 150), ("2026-01-14", "partner", 45, 150)]
    rows = [{ts_col: ts, "device": d, "channel": ch, "visits": 1000, "conversions": k}
            for ts, ch, mc, dc in sched for d, k in (("mobile", mc), ("desktop", dc))]
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _create_sqlite(path: Path) -> Path:
    rows = [("organic", "mobile", "alice@secret-corp.example", "9999", 120, 12),
            ("paid", "mobile", "bob@secret-corp.example", "8888", 150, 8),
            ("social", "desktop", "carol@secret-corp.example", "9999", 200, 22),
            ("organic", "desktop", "dave@secret-corp.example", "8888", 180, 19)]
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE clicks (channel TEXT, device TEXT, customer_email TEXT, "
                     "ssn_last4 TEXT, visits INTEGER, conversions INTEGER)")
        conn.executemany("INSERT INTO clicks VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    return path


def test_mcp_server_exposes_read_only_tools_and_strict_schemas() -> None:
    tools = {tool.name: tool for tool in _list_tools(mcp).tools}
    assert set(tools) == {_CSV_TOOL, _SQLITE_TOOL}
    for tool in tools.values():
        ann = tool.annotations
        assert ann is not None
        assert (ann.read_only_hint, ann.destructive_hint) == (True, False)
        assert (ann.idempotent_hint, ann.open_world_hint) == (True, False)
        assert tool.input_schema["additionalProperties"] is False
        assert tool.output_schema is not None and not tool.output_schema["additionalProperties"]

    csv_in = tools[_CSV_TOOL].input_schema
    assert csv_in["required"] == ["file_path"]
    mode_prop = csv_in["properties"]["mode"]
    assert mode_prop["enum"] == ["wow", "yoy"] and mode_prop["default"] == "wow"
    assert csv_in["properties"]["timestamp_col"]["default"] == "timestamp"
    assert tools[_SQLITE_TOOL].input_schema["required"] == ["db_path", "table_name"]


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        (_CSV_TOOL, {"file_path": "metrics.csv", "extra": 1}), (_CSV_TOOL, {"file_path": 123}),
        (_CSV_TOOL, {"file_path": "metrics.csv", "mode": "daily"}),
        (_CSV_TOOL, {"file_path": "metrics.csv", "timestamp_col": "ts; DROP TABLE x"}),
        (_SQLITE_TOOL, {"db_path": "db.sqlite", "table_name": "t", "extra": 1}),
        (_SQLITE_TOOL, {"db_path": "db.sqlite", "table_name": "t; DROP TABLE t"}),
        (_SQLITE_TOOL, {"db_path": "db.sqlite", "table_name": "main.clicks"}),
    ],
)
def test_tools_reject_strict_schema_and_identifier_violations(
    tool_name: str, arguments: dict[str, Any]
) -> None:
    assert _call(mcp, tool_name, arguments).is_error is True


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        *[( _CSV_TOOL, {"file_path": p} ) for p in (
            "", "   ", "bad\x00.csv", "../secret.csv", "subdir/../../secret.csv",
            "..\\secret.csv", "nested\\..\\secret.csv", "file:///tmp/metrics.csv",
            "https://example.com/metrics.csv", "notes.txt", "metrics.parquet",
            "metrics.sqlite", "no_extension", "metrics.csv.bak",
        )],
        *[
            (_SQLITE_TOOL, {"db_path": p, "table_name": "clicks"})
            for p in ("../m.sqlite", "..\\m.db", "file:///a.sqlite", "m.csv", "a.txt", "b\x00.db")
        ],
    ],
)
def test_tools_reject_path_traversal_uris_and_disallowed_extensions(
    tool_name: str, args: dict[str, Any]
) -> None:
    assert _call(mcp, tool_name, args).is_error is True


def test_allowed_root_blocks_paths_outside_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    sandbox, outside = tmp_path / "sandbox", tmp_path / "outside"
    sandbox.mkdir()
    outside.mkdir()
    inside_csv, outside_csv = _write_csv(sandbox / "in.csv"), _write_csv(outside / "out.csv")
    sandboxed = create_mcp_server(allowed_root=sandbox)
    ok_res = _call(sandboxed, _CSV_TOOL, {"file_path": "in.csv"})
    assert ok_res.is_error is False
    parsed_ok = AnalyzeMetricCsvOutput.model_validate(ok_res.structured_content)
    assert Path(parsed_ok.file_path) == inside_csv.resolve()
    blocked = _call(sandboxed, _CSV_TOOL, {"file_path": str(outside_csv)})
    assert blocked.is_error is True and "allowed root" in _text(blocked)
    monkeypatch.setenv("RCA_MCP_ALLOWED_ROOT", str(sandbox))
    env_blocked = _call(mcp, _CSV_TOOL, {"file_path": str(outside_csv)})
    assert env_blocked.is_error is True and "allowed root" in _text(env_blocked)


def test_analyze_metric_csv_deterministic_wow_and_confidence_tiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    csv_path = _write_csv(tmp_path / "metrics.csv")
    first = _call(mcp, _CSV_TOOL, {"file_path": str(csv_path)})
    second = _call(mcp, _CSV_TOOL, {"file_path": str(csv_path)})
    assert first.is_error is False and second.is_error is False
    out1 = AnalyzeMetricCsvOutput.model_validate(first.structured_content)
    out2 = AnalyzeMetricCsvOutput.model_validate(second.structured_content)
    out_text = AnalyzeMetricCsvOutput.model_validate(json.loads(_text(first)))
    assert out1.model_dump() == out2.model_dump() == out_text.model_dump()
    assert out1.mode == "wow" and out1.narrative_source == "deterministic_fallback"
    assert out1.narrative.startswith("[Deterministic fallback]")
    assert out1.findings and out1.subgroups
    assert out1.rate_delta == pytest.approx(out1.current_rate - out1.baseline_rate)
    assert all(
        f.rate_effect + f.mix_effect + f.interaction_effect == pytest.approx(f.contribution)
        for f in out1.findings
    )
    for tier in ("high", "moderate", "noise"):
        assert getattr(out1.confidence_tiers, tier) == sum(
            1 for f in out1.findings if f.confidence_tier == tier
        )
    assert out1.confidence_tiers.high >= 1 and out1.confidence_tiers.noise >= 1
    assert any(
        f.dimension == "device" and f.segment == "mobile" and f.confidence_tier == "high"
        for f in out1.findings
    )


def test_analyze_metric_csv_yoy_custom_timestamp_and_mocked_gemini(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    monkeypatch.setattr(llm_adapter, "_generate_with_gemini", lambda p, k: "Mocked YoY narrative.")
    yoy_path = tmp_path / "yoy.csv"
    yoy_rows = [
        ("2024-05-01", "mobile", 80), ("2024-05-01", "desktop", 80),
        ("2025-06-01", "mobile", 20), ("2025-06-01", "desktop", 80),
    ]
    pd.DataFrame(
        [{"event_date": ts, "device": d, "visits": 400, "conversions": c} for ts, d, c in yoy_rows]
    ).to_csv(yoy_path, index=False)
    res = _call(
        mcp, _CSV_TOOL, {"file_path": str(yoy_path), "mode": "yoy", "timestamp_col": "event_date"}
    )
    assert res.is_error is False
    parsed = AnalyzeMetricCsvOutput.model_validate(res.structured_content)
    assert parsed.mode == "yoy" and parsed.timestamp_col == "event_date"
    assert parsed.narrative_source == "gemini"
    assert parsed.narrative == "[Gemini] Mocked YoY narrative."
    assert any(f.dimension == "device" and f.segment == "mobile" for f in parsed.findings)


def test_analyze_metric_csv_handles_bad_csv_and_scrubs_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-secret-mcp-key-999"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"timestamp": "2026-01-01", "device": "mobile", "visits": 10}]).to_csv(
        bad_csv, index=False
    )
    missing_col = _call(mcp, _CSV_TOOL, {"file_path": str(bad_csv)})
    assert missing_col.is_error is True and "conversions" in _text(missing_col)

    def raise_secret(*_args: object, **_kwargs: object) -> object:
        raise ValueError(f"boom with {secret}\nTraceback (most recent call last):")

    monkeypatch.setattr(mcp_server, "run_timeseries_analysis", raise_secret)
    scrubbed = _call(mcp, _CSV_TOOL, {"file_path": str(_write_csv(tmp_path / "ok.csv"))})
    text = _text(scrubbed)
    assert scrubbed.is_error is True
    assert secret not in text and "[REDACTED]" in text and "\n" not in text


def test_inspect_sqlite_metric_schema_lists_columns_and_cardinalities_without_pii(
    tmp_path: Path,
) -> None:
    db_path = _create_sqlite(tmp_path / "metrics.sqlite")
    res = _call(mcp, _SQLITE_TOOL, {"db_path": str(db_path), "table_name": "clicks"})
    assert res.is_error is False
    parsed = InspectSqliteMetricSchemaOutput.model_validate(res.structured_content)
    parsed_text = InspectSqliteMetricSchemaOutput.model_validate(json.loads(_text(res)))
    assert parsed.model_dump() == parsed_text.model_dump()
    assert parsed.read_only is True and parsed.pii_rows_returned == 0
    assert [c.name for c in parsed.columns] == [
        "channel", "device", "customer_email", "ssn_last4", "visits", "conversions"
    ]
    assert parsed.cardinalities == {
        "channel": 3, "device": 2, "customer_email": 4,
        "ssn_last4": 2, "visits": 4, "conversions": 4,
    }
    for raw_value in ("alice@secret-corp.example", "secret-corp", "9999", "organic"):
        assert raw_value not in _text(res)
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM clicks").fetchone() == (4,)
    missing_tbl = _call(mcp, _SQLITE_TOOL, {"db_path": str(db_path), "table_name": "missing_tbl"})
    assert missing_tbl.is_error is True and "missing_tbl" in _text(missing_tbl)
    missing_db = _call(
        mcp, _SQLITE_TOOL, {"db_path": str(tmp_path / "missing.sqlite"), "table_name": "clicks"}
    )
    assert missing_db.is_error is True
