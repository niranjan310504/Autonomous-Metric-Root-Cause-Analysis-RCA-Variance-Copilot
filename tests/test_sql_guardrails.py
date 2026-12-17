import pandas as pd
import pytest

from db.duckdb_manager import DuckDBManager, validate_read_only_sql


def test_query_results_are_bounded() -> None:
    with DuckDBManager(max_rows=2) as manager:
        manager.register_dataframe("metrics", pd.DataFrame({"value": [1, 2, 3]}))
        with pytest.raises(ValueError, match="max_rows=2"):
            manager.run_read_only("SELECT * FROM metrics")

        truncated = manager.run_read_only("SELECT * FROM metrics", allow_truncation=True)
        assert len(truncated) == 2

        exact = manager.run_read_only("SELECT * FROM metrics LIMIT 2")
        assert len(exact) == 2


def test_multi_statement_and_mutation_are_rejected() -> None:
    with DuckDBManager() as manager:
        with pytest.raises(ValueError, match="read-only"):
            manager.run_read_only("SELECT 1; DROP TABLE metrics")
        with pytest.raises(ValueError, match="read-only"):
            manager.run_read_only("DELETE FROM metrics")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT 1;", "SELECT 1"),
        (
            "WITH cte AS (SELECT value FROM metrics) "
            "SELECT * FROM (SELECT value FROM cte) AS sub",
            "WITH cte AS (SELECT value FROM metrics) "
            "SELECT * FROM (SELECT value FROM cte) AS sub",
        ),
        (
            "SELECT 1 AS value UNION ALL SELECT 2 AS value",
            "SELECT 1 AS value UNION ALL SELECT 2 AS value",
        ),
        (
            "SELECT 'a;b -- /* drop' AS label FROM metrics WHERE label = 'update'",
            "SELECT 'a;b -- /* drop' AS label FROM metrics WHERE label = 'update'",
        ),
    ],
)
def test_valid_read_only_queries_pass_ast_validation(query: str, expected: str) -> None:
    assert validate_read_only_sql(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "SELECT 1; SELECT 2",
        "SELECT 1;;",
        "SELECT 1 -- trailing comment",
        "SELECT /* inline */ 1",
        "SELECT 1 /**/",
        "/* leading */ SELECT 1",
        "-- comment only",
        "CREATE TABLE t (x INT)",
        "ALTER TABLE metrics ADD COLUMN x INT",
        "TRUNCATE TABLE metrics",
        "INSERT INTO metrics VALUES (1)",
        "UPDATE metrics SET value = 1",
        "REPLACE INTO metrics VALUES (1)",
        "ATTACH 'x.sqlite' AS remote_db (TYPE SQLITE)",
        "DETACH remote_db",
        "COPY metrics TO 'out.csv'",
        "INSTALL postgres",
        "LOAD postgres",
        "PRAGMA version",
        "CALL duckdb_tables()",
        "SET threads = 1",
        "FROM metrics",
        "SELECT * INTO copied_metrics FROM metrics",
        "WITH d AS (DELETE FROM metrics RETURNING *) SELECT * FROM d",
        "SELECT * FROM (WITH u AS (UPDATE metrics SET value = 0 RETURNING *) SELECT * FROM u) AS s",
        (
            "SELECT * FROM metrics WHERE value IN ("
            "SELECT value FROM (WITH c AS (INSERT INTO metrics VALUES (1) RETURNING value) "
            "SELECT value FROM c))"
        ),
        "WITH a AS (ATTACH 'x.sqlite' AS db) SELECT * FROM a",
        "WITH i AS (INSTALL httpfs) SELECT * FROM i",
        "WITH c AS (CREATE TABLE t (x INT)) SELECT * FROM c",
        "WITH c AS (COPY metrics TO 'out.csv') SELECT * FROM c",
        "WITH c AS (LOAD postgres) SELECT * FROM c",
    ],
)
def test_ast_guardrail_rejects_comments_multistatements_and_nested_mutations(query: str) -> None:
    with pytest.raises(ValueError, match="read-only"):
        validate_read_only_sql(query)


def test_query_timeout_interrupts_long_running_query() -> None:
    with DuckDBManager(timeout_seconds=0.05) as manager:
        with pytest.raises(TimeoutError, match="timeout"):
            manager.run_read_only("SELECT COUNT(*) FROM range(100000000) AS a, range(100) AS b")
