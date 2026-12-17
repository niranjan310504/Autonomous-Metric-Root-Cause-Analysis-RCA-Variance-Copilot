"""AST-based SQL guardrails for read-only DuckDB analytical queries."""

from __future__ import annotations

import re

import sqlglot
from sqlglot import ErrorLevel, TokenType, exp
from sqlglot.errors import SqlglotError

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_SIMPLE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SELECT_OR_WITH = re.compile(r"^(select|with)\b", re.IGNORECASE)

_ALLOWED_ROOT_NODES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

_FORBIDDEN_AST_NODES: tuple[type[exp.Expression], ...] = (
    exp.Create,
    exp.Drop,
    exp.DropPartition,
    exp.DropPrimaryKey,
    exp.Alter,
    exp.AlterColumn,
    exp.AlterDistStyle,
    exp.AlterIndex,
    exp.AlterModifySqlSecurity,
    exp.AlterRename,
    exp.AlterSession,
    exp.AlterSet,
    exp.AlterSortKey,
    exp.TruncateTable,
    exp.Undrop,
    exp.Replace,
    exp.ReplaceColumns,
    exp.ReplacePartition,
    exp.Insert,
    exp.ConditionalInsert,
    exp.MultitableInserts,
    exp.Update,
    exp.Delete,
    exp.AnalyzeDelete,
    exp.Merge,
    exp.Attach,
    exp.Detach,
    exp.Copy,
    exp.Install,
    exp.LoadData,
    exp.Command,
    exp.Into,
    exp.Pragma,
    exp.Set,
    exp.SetItem,
    exp.SetProperty,
    exp.SetConfigProperty,
    exp.SettingsProperty,
    exp.Use,
    exp.Execute,
    exp.ExecuteImmediate,
    exp.ExecuteSql,
    exp.Export,
    exp.Grant,
    exp.Revoke,
    exp.Commit,
    exp.Rollback,
    exp.Transaction,
    exp.Describe,
    exp.Show,
    exp.Summarize,
)


def _parse_single_read_only_ast(query: str) -> tuple[str, exp.Expression]:
    """Tokenize and parse a single comment-free SELECT/CTE query into an AST."""

    stripped = query.strip()
    if not stripped:
        raise ValueError("query must not be empty")

    try:
        tokens = sqlglot.tokenize(stripped, read="duckdb")
    except SqlglotError as exc:
        raise ValueError("only read-only SQL queries are allowed") from exc

    if not tokens:
        raise ValueError("only read-only SQL queries are allowed")
    if any(token.comments for token in tokens):
        raise ValueError("only read-only SQL queries without comments are allowed")

    semicolon_positions = [
        index for index, token in enumerate(tokens) if token.token_type == TokenType.SEMICOLON
    ]
    if len(semicolon_positions) > 1 or (
        len(semicolon_positions) == 1 and semicolon_positions[0] != len(tokens) - 1
    ):
        raise ValueError("only single read-only SQL queries are allowed")

    normalized = stripped[:-1].strip() if semicolon_positions else stripped
    if not normalized:
        raise ValueError("query must not be empty")
    if not _SELECT_OR_WITH.match(normalized):
        raise ValueError("only read-only SELECT or WITH SQL queries are allowed")

    try:
        statements = sqlglot.parse(normalized, read="duckdb", error_level=ErrorLevel.RAISE)
    except SqlglotError as exc:
        raise ValueError("only read-only SQL queries are allowed") from exc

    if len(statements) != 1 or statements[0] is None:
        raise ValueError("only single read-only SQL queries are allowed")

    root = statements[0]
    if not isinstance(root, _ALLOWED_ROOT_NODES):
        raise ValueError("only read-only SELECT or WITH SQL queries are allowed")

    for node in root.walk():
        if getattr(node, "comments", None):
            raise ValueError("only read-only SQL queries without comments are allowed")
        if isinstance(node, _FORBIDDEN_AST_NODES):
            raise ValueError("only read-only SQL queries are allowed")

    return normalized, root


def validate_read_only_sql(query: str) -> str:
    """Validate a single read-only SELECT/CTE query using sqlglot AST inspection."""

    normalized, _ = _parse_single_read_only_ast(query)
    return normalized


def validate_identifier(value: str, label: str) -> str:
    """Validate a potentially schema-qualified SQL identifier."""

    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be a valid SQL identifier")
    return value


def validate_simple_identifier(value: str, label: str) -> str:
    """Validate an unqualified SQL identifier such as an alias or column name."""

    if not _SIMPLE_IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be a valid SQL identifier")
    return value


def sql_literal(value: str) -> str:
    """Quote a SQL string literal safely."""

    return "'" + value.replace("'", "''") + "'"


def validate_where_clause(where_clause: str) -> str:
    """Validate a WHERE predicate via AST parsing without allowing parenthesis breakout."""

    stripped = where_clause.strip()
    if not stripped:
        raise ValueError("where_clause must not be empty")
    try:
        _, root = _parse_single_read_only_ast(f"SELECT 1 FROM _rca_probe WHERE ({stripped})")
    except ValueError as exc:
        raise ValueError("where_clause contains unsafe SQL") from exc
    where_node = root.args.get("where")
    if not isinstance(root, exp.Select) or not isinstance(where_node, exp.Where):
        raise ValueError("where_clause contains unsafe SQL")
    if not isinstance(where_node.this, exp.Paren):
        raise ValueError("where_clause contains unsafe SQL")
    return stripped
