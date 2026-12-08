"""
AST-based SQL security validator using `sqlglot`.

Instead of fragile keyword or regex matching, this module parses the incoming
SQL string into an Abstract Syntax Tree (AST) using the target SQL dialect and
strictly enforces read-only analytics rules:

1. Blocks null bytes and MySQL executable conditional comments (`/*! ... */`).
2. Requires exactly ONE SQL statement (blocks multi-statement injection).
3. Allows ONLY read-only `SELECT`, `UNION`, `INTERSECT`, `EXCEPT`, and safe
   read-only `WITH` CTEs.
4. Walks every node in the AST to reject any modifying, DDL, transaction,
   locking (`FOR UPDATE` / `LOCK IN SHARE MODE`), file-export (`INTO OUTFILE`),
   session-variable assignment (`@x := ...`), or administrative node—even when
   nested inside CTEs or subqueries.
5. Rejects dangerous functions (`SLEEP`, `BENCHMARK`, `LOAD_FILE`, etc.) and
   protected MySQL system schemas (`mysql`, `sys`, `performance_schema`,
   `information_schema`).
6. Automatically enforces a safe upper bound on `LIMIT` and emits clean,
   comment-stripped SQL (`comments=False`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


@dataclass(frozen=True)
class SQLValidationResult:
    """Structured result returned by `validate_read_only_sql`."""

    is_valid: bool
    normalized_sql: str = ""
    error: str = ""


# Root expression types permitted for read-only analytics queries
ALLOWED_ROOT_TYPES = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

# Forbidden AST node types anywhere in the query tree
FORBIDDEN_NODE_TYPES = tuple(
    node
    for node in (
        getattr(exp, "Insert", None),
        getattr(exp, "Update", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Alter", None),
        getattr(exp, "Create", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Replace", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Command", None),
        getattr(exp, "Set", None),
        getattr(exp, "Use", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Into", None),
        getattr(exp, "Lock", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
        getattr(exp, "Kill", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Show", None),
        getattr(exp, "Describe", None),
        getattr(exp, "Call", None),
        getattr(exp, "Execute", None),
        getattr(exp, "Prepare", None),
        getattr(exp, "Parameter", None),
        getattr(exp, "SessionParameter", None),
        getattr(exp, "PropertyEQ", None),
    )
    if node is not None
)

# Dangerous SQL functions (DoS / file exfiltration / lock abuse / system probing)
BLOCKED_FUNCTIONS = {
    "sleep",
    "benchmark",
    "load_file",
    "sys_exec",
    "sys_eval",
    "get_lock",
    "release_lock",
    "release_all_locks",
    "is_free_lock",
    "is_used_lock",
    "wait_for_executed_gtid_set",
}

# Protected MySQL system schemas users/AI should not query directly
BLOCKED_SCHEMAS = {
    "mysql",
    "sys",
    "performance_schema",
    "information_schema",
}

# MySQL version-conditional executable comments (e.g., /*!50000 ... */)
MYSQL_CONDITIONAL_COMMENT_RE = re.compile(r"/\*!")


def validate_read_only_sql(
    query: str,
    max_rows: int = 200,
    dialect: str = "mysql",
) -> SQLValidationResult:
    """
    Validate and safely cap a read-only SQL query using `sqlglot`.

    Returns a `SQLValidationResult` with `is_valid=True` and comment-free
    `normalized_sql` on success, or `is_valid=False` and a clear `error`
    message on rejection.
    """
    raw_sql = (query or "").strip()
    if not raw_sql:
        return SQLValidationResult(is_valid=False, error="SQL query cannot be empty.")

    if "\x00" in raw_sql:
        return SQLValidationResult(is_valid=False, error="SQL query contains invalid null bytes.")

    # Reject MySQL executable conditional comments before AST parsing
    if MYSQL_CONDITIONAL_COMMENT_RE.search(raw_sql):
        return SQLValidationResult(
            is_valid=False,
            error="MySQL executable conditional comments (/*! ... */) are not permitted.",
        )

    try:
        parsed_statements = sqlglot.parse(raw_sql, read=dialect)
    except ParseError as exc:
        return SQLValidationResult(
            is_valid=False,
            error=f"SQL syntax error: {exc}",
        )

    non_empty = [stmt for stmt in parsed_statements if stmt is not None]
    if len(non_empty) == 0:
        return SQLValidationResult(is_valid=False, error="SQL query cannot be empty.")
    if len(non_empty) > 1:
        return SQLValidationResult(
            is_valid=False,
            error="Multiple SQL statements are blocked. Please provide a single SELECT query.",
        )

    tree = non_empty[0]

    # 1. Verify root AST node is a permitted read-only query type
    if not isinstance(tree, ALLOWED_ROOT_TYPES):
        return SQLValidationResult(
            is_valid=False,
            error=(
                "Only read-only SELECT queries (including WITH CTEs and UNIONs) are allowed. "
                f"Rejected statement type: {type(tree).__name__}."
            ),
        )

    # 2. Walk every node in the AST to catch nested mutations, locks, variables, or exports
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            return SQLValidationResult(
                is_valid=False,
                error=f"Forbidden SQL operation detected inside query: {type(node).__name__}.",
            )

        if isinstance(node, exp.Select) and node.args.get("locks"):
            return SQLValidationResult(
                is_valid=False,
                error="Row-locking clauses (FOR UPDATE / LOCK IN SHARE MODE) are not permitted.",
            )

        if isinstance(node, exp.Select) and node.args.get("into"):
            return SQLValidationResult(
                is_valid=False,
                error="SELECT INTO / OUTFILE clauses are not permitted.",
            )

        if isinstance(node, exp.Func):
            func_name = (node.sql_name() or "").lower()
            if func_name in BLOCKED_FUNCTIONS:
                return SQLValidationResult(
                    is_valid=False,
                    error=f"Function '{func_name.upper()}()' is blocked for security.",
                )
        if isinstance(node, exp.Anonymous):
            anon_name = (node.name or "").lower()
            if anon_name in BLOCKED_FUNCTIONS:
                return SQLValidationResult(
                    is_valid=False,
                    error=f"Function '{anon_name.upper()}()' is blocked for security.",
                )

        if isinstance(node, exp.Table):
            schema_name = (node.db or "").lower()
            if schema_name in BLOCKED_SCHEMAS:
                return SQLValidationResult(
                    is_valid=False,
                    error=f"Access to system schema '{schema_name}' is not permitted.",
                )

    # 3. Enforce a safe maximum LIMIT on the outer query
    safe_limit = max(1, min(int(max_rows), 1000))
    existing_limit = tree.args.get("limit")
    if existing_limit is None:
        tree = tree.limit(safe_limit)
    else:
        limit_expr = existing_limit.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            requested = int(limit_expr.this)
            if requested > safe_limit:
                tree = tree.limit(safe_limit)
        else:
            tree = tree.limit(safe_limit)

    # Emit clean, comment-free SQL
    normalized_sql = tree.sql(dialect=dialect, comments=False)
    return SQLValidationResult(is_valid=True, normalized_sql=normalized_sql)
