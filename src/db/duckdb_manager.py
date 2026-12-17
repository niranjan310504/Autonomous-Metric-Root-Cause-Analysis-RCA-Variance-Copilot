"""Safe, read-only DuckDB access for analytical agents."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path
from typing import Any, cast

import duckdb
import pandas as pd

from db.sql_guardrails import (
    sql_literal,
    validate_identifier,
    validate_simple_identifier,
    validate_where_clause,
)
from db.sql_guardrails import (
    validate_read_only_sql as validate_read_only_sql,
)

__all__ = ["DuckDBManager", "validate_read_only_sql"]


class DuckDBManager:
    """Own a bounded DuckDB connection and expose only analytical operations."""

    def __init__(
        self, database: str | Path = ":memory:", max_rows: int = 500, timeout_seconds: float = 5.0
    ) -> None:
        if max_rows < 1 or timeout_seconds <= 0:
            raise ValueError("max_rows and timeout_seconds must be positive")
        self._database = str(database)
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds
        self._connection = duckdb.connect(self._database, read_only=self._database != ":memory:")
        self._attached_aliases: set[str] = set()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> DuckDBManager:
        return self

    def __exit__(self, *_: object) -> None:
        try:
            for alias in tuple(self._attached_aliases):
                self.detach_database(alias)
        finally:
            self.close()

    def attach_database(
        self, db_type: str, connection_string: str, alias: str = "remote_db"
    ) -> None:
        """Attach a live database using a dedicated read-only path."""

        normalized_type = db_type.strip().lower()
        safe_alias = validate_simple_identifier(alias, "database alias")
        if not connection_string:
            raise ValueError("connection_string must not be empty")
        if safe_alias in self._attached_aliases:
            raise ValueError(f"database alias '{safe_alias}' is already attached")

        try:
            if normalized_type == "sqlite":
                self._connection.execute("LOAD sqlite")
                statement = (
                    f"ATTACH {sql_literal(connection_string)} AS {safe_alias} "
                    "(TYPE SQLITE, READ_ONLY)"
                )
            elif normalized_type in {"postgres", "postgresql"}:
                self._connection.execute("INSTALL postgres")
                self._connection.execute("LOAD postgres")
                statement = (
                    f"ATTACH {sql_literal(connection_string)} AS {safe_alias} "
                    "(TYPE POSTGRES, READ_ONLY)"
                )
            else:
                raise ValueError("db_type must be 'sqlite' or 'postgresql'")
            self._connection.execute(statement)
        except ValueError:
            raise
        except duckdb.Error as exc:
            raise ValueError(f"failed to attach {normalized_type} database") from exc
        self._attached_aliases.add(safe_alias)

    def list_tables(self, alias: str = "remote_db") -> list[str]:
        """Return attached base-table names without reading table rows."""

        safe_alias = validate_simple_identifier(alias, "database alias")
        try:
            rows = self._connection.execute(
                "SELECT table_name "
                "FROM information_schema.tables "
                f"WHERE table_catalog = {sql_literal(safe_alias)} "
                "AND table_type = 'BASE TABLE' ORDER BY table_name"
            ).fetchall()
        except duckdb.Error as exc:
            raise ValueError("failed to list tables") from exc
        return [str(row[0]) for row in rows]

    def detach_database(self, alias: str = "remote_db") -> None:
        """Detach a previously attached database."""

        safe_alias = validate_simple_identifier(alias, "database alias")
        if safe_alias not in self._attached_aliases:
            return
        try:
            self._connection.execute(f"DETACH {safe_alias}")
        except duckdb.Error as exc:
            raise ValueError("failed to detach database") from exc
        self._attached_aliases.discard(safe_alias)

    def register_dataframe(self, name: str, frame: pd.DataFrame) -> None:
        safe_name = validate_simple_identifier(name, "table name")
        self._connection.register(safe_name, frame)

    def schema(self, table_name: str) -> list[dict[str, str]]:
        safe_table = validate_identifier(table_name, "table")
        rows = self._connection.execute(f"DESCRIBE {safe_table}").fetchall()
        return [{"name": str(row[0]), "type": str(row[1])} for row in rows]

    def _execute_bounded_query(
        self,
        query: str,
        alias: str,
        error_prefix: str,
        *,
        max_rows: int | None = None,
        allow_truncation: bool = False,
        include_error_detail: bool = True,
    ) -> pd.DataFrame:
        effective_limit = self.max_rows if max_rows is None else max_rows
        if effective_limit < 1:
            raise ValueError("max_rows must be positive")
        fetch_limit = effective_limit if allow_truncation else effective_limit + 1
        bounded_query = f"SELECT * FROM ({query}) AS {alias} LIMIT {fetch_limit}"

        lock = threading.Lock()
        finished = False
        timed_out = threading.Event()

        def _on_timeout() -> None:
            with lock:
                if finished:
                    return
                timed_out.set()
                with suppress(duckdb.Error):
                    self._connection.interrupt()

        started = time.monotonic()
        timer = threading.Timer(self.timeout_seconds, _on_timeout)
        timer.daemon = True
        timer.start()
        try:
            result = self._connection.execute(bounded_query).fetchdf()
        except duckdb.Error as exc:
            if timed_out.is_set():
                raise TimeoutError(f"{error_prefix} exceeded the configured timeout") from exc
            detail = f": {exc}" if include_error_detail else ""
            raise ValueError(f"{error_prefix} failed{detail}") from exc
        finally:
            with lock:
                finished = True
            timer.cancel()

        if timed_out.is_set() or (time.monotonic() - started > self.timeout_seconds):
            raise TimeoutError(f"{error_prefix} exceeded the configured timeout")
        if not allow_truncation and len(result) > effective_limit:
            raise ValueError(
                f"{error_prefix} exceeded max_rows={effective_limit}; "
                "refine the query, raise max_rows, or pass allow_truncation=True"
            )
        return result

    def run_read_only(
        self,
        query: str,
        *,
        max_rows: int | None = None,
        allow_truncation: bool = False,
    ) -> pd.DataFrame:
        """Execute a validated read-only query with timeout and overflow detection."""

        safe_query = validate_read_only_sql(query)
        return self._execute_bounded_query(
            safe_query,
            "_rca_result",
            "analytical query",
            max_rows=max_rows,
            allow_truncation=allow_truncation,
            include_error_detail=True,
        )

    def query_aggregated_metric(
        self,
        table: str,
        dimensions: list[str],
        numerator: str,
        denominator: str,
        where_clause: str | None = None,
        *,
        max_rows: int | None = None,
        allow_truncation: bool = False,
    ) -> pd.DataFrame:
        """Push down a grouped metric aggregation and return only aggregate rows."""

        safe_table = validate_identifier(table, "table")
        if not dimensions:
            raise ValueError("dimensions must not be empty")
        safe_dimensions = [validate_identifier(item, "dimension") for item in dimensions]
        safe_numerator = validate_identifier(numerator, "numerator")
        safe_denominator = validate_identifier(denominator, "denominator")
        dimension_sql = ", ".join(safe_dimensions)
        where_sql = f" WHERE ({validate_where_clause(where_clause)})" if where_clause else ""
        query = (
            f"SELECT {dimension_sql}, SUM({safe_numerator}) AS {safe_numerator}, "
            f"SUM({safe_denominator}) AS {safe_denominator} "
            f"FROM {safe_table}{where_sql} GROUP BY {dimension_sql}"
        )
        return self._execute_bounded_query(
            query,
            "_rca_aggregate",
            "aggregated metric query",
            max_rows=max_rows,
            allow_truncation=allow_truncation,
            include_error_detail=False,
        )

    def cardinalities(
        self, table_name: str, columns: Iterable[str], limit: int = 20
    ) -> dict[str, int]:
        if limit < 1:
            raise ValueError("limit must be positive")
        safe_table = validate_identifier(table_name, "table")
        results: dict[str, int] = {}
        for column in columns:
            safe_column = validate_simple_identifier(column, "column")
            result = self.run_read_only(
                f"SELECT COUNT(DISTINCT {safe_column}) AS cardinality FROM {safe_table}"
            )
            cardinality = cast(Any, result.iloc[0, 0])
            results[column] = min(int(cardinality), limit)
        return results
