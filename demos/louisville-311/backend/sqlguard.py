"""Gate between model-written SQL and DuckDB.

Ported from wildfire-atlas/backend/sqlguard.py; the one change is that the
allowed tables are a set (Phase 1 has only `requests`; later phases add the
derived stats tables) instead of a single name.

It is one of two fences -- the other is the DuckDB connection itself (see
store.py), which holds the data in memory with external access disabled and
its configuration locked, so even SQL that slipped past this check could not
reach a file or the network.

Rules, all enforced on the parsed tree rather than by string matching:
  - exactly one statement, and it is a SELECT (CTEs allowed)
  - every table referenced is in ALLOWED_TABLES or a CTE defined in the query
  - no function from the file/network/settings/full-text-index families
  - a LIMIT no larger than MAX_ROWS is always present
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

TABLE = "requests"  # the table map filters (guard_where) are written against
ALLOWED_TABLES = frozenset({TABLE, "coverage"})   # coverage: which fields each year has (Phase 3)
MAX_ROWS = 500

# Prefix/name denylist. Defence in depth only: with enable_external_access off
# DuckDB refuses these anyway, but a refusal here gives the model a readable
# error to repair against instead of a DuckDB permission exception. `fts_` and
# `match_bm25`: full-text search is a tool (Phase 7), not model SQL.
_DENY_PREFIXES = ("read_", "write_", "parquet_", "sniff_", "glob", "duckdb_", "pragma_", "icu_", "fts_")
_DENY_NAMES = {
    "query", "query_table", "getenv", "current_setting", "load", "install",
    "copy", "export", "import", "attach", "detach", "httpfs", "from_json", "match_bm25",
}


class SQLRejected(ValueError):
    """The statement is not allowed to run. The message is safe to show and to
    hand back to the model for one repair attempt."""


def _function_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return (node.sql_name() or "").lower()


def _check_tree(tree: exp.Expression) -> None:
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if table.args.get("db") or table.args.get("catalog"):
            raise SQLRejected(f"qualified table names are not allowed: {table.sql()}")
        if not isinstance(table.this, exp.Identifier):
            # FROM read_csv('...') and other table functions parse to a Table
            # whose `this` is a function call, not a name.
            raise SQLRejected(f"table functions are not allowed: {table.sql()}")
        name = table.name.lower()
        if name not in ALLOWED_TABLES and name not in ctes:
            raise SQLRejected(f"unknown table '{table.name}': only {', '.join(sorted(ALLOWED_TABLES))} can be queried")
    for fn in tree.find_all(exp.Func):
        name = _function_name(fn)
        if name in _DENY_NAMES or name.startswith(_DENY_PREFIXES):
            raise SQLRejected(f"function '{name}' is not allowed")
    if tree.find(exp.Placeholder):
        # A `?` would shift the bound parameters of the query it is spliced into.
        raise SQLRejected("parameter placeholders are not allowed; write literal values")
    for bad in (exp.Command, exp.Pragma, exp.Set, exp.Use):
        if tree.find(bad):
            raise SQLRejected("only plain SELECT queries can run")


def _parse_single(sql: str) -> exp.Expression:
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise SQLRejected(f"could not parse SQL: {str(e).splitlines()[0]}") from None
    if len(statements) != 1:
        raise SQLRejected(f"exactly one statement is allowed, got {len(statements)}")
    return statements[0]


def guard_select(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Return a normalized, LIMIT-capped SELECT, or raise SQLRejected."""
    tree = _parse_single(sql.strip().rstrip(";"))
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise SQLRejected(f"only SELECT is allowed, got {tree.key.upper()}")
    _check_tree(tree)

    limit = tree.args.get("limit")
    current = None
    if limit is not None:
        try:
            current = int(limit.expression.name)
        except (AttributeError, TypeError, ValueError):
            current = None  # LIMIT on an expression: replace it with ours
    if current is None or current > max_rows:
        tree = tree.limit(max_rows, copy=False)
    return tree.sql(dialect="duckdb")


def guard_where(where: str) -> str:
    """Validate a bare boolean predicate over `requests` (the map filter the
    model proposes) and return it normalized, or raise SQLRejected.

    It is checked as `SELECT 1 FROM requests WHERE <predicate>` and must come
    back as exactly that shape -- a predicate cannot smuggle in a UNION, a
    second statement, or a different FROM.
    """
    where = (where or "").strip().rstrip(";")
    if not where:
        return ""
    tree = _parse_single(f"SELECT 1 FROM {TABLE} WHERE {where}")
    if not isinstance(tree, exp.Select):
        raise SQLRejected("map filter must be a plain predicate")
    froms = tree.args.get("from")
    extra = [k for k in ("joins", "group", "having", "order", "limit", "with") if tree.args.get(k)]
    if froms is None or froms.this.name.lower() != TABLE or extra:
        raise SQLRejected("map filter must be a plain predicate")
    _check_tree(tree)
    return tree.args["where"].this.sql(dialect="duckdb")
