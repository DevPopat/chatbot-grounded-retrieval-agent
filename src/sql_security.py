"""SQL validation and sanitization layer.

Ensures only safe, read-only queries reach the database.
"""

import re

import sqlparse
from sqlparse.sql import Token
from sqlparse.tokens import Keyword, DML, DDL

from src.config import BLOCKED_SQL_KEYWORDS, MAX_LIMIT


class SecurityError(Exception):
    """Raised when a SQL query violates security rules."""


def _walk_tokens(parsed):
    """Recursively yield all tokens from a parsed SQL statement."""
    for token in parsed.tokens:
        yield token
        if hasattr(token, "tokens"):
            yield from _walk_tokens(token)


def _is_blocked_keyword(token: Token) -> bool:
    """Check if a token is a blocked SQL keyword (not inside a string literal)."""
    if token.ttype in (Keyword, DML, DDL, Keyword.DML, Keyword.DDL):
        return token.normalized.upper() in BLOCKED_SQL_KEYWORDS
    return False


def _cap_limits(sql: str) -> str:
    """Cap all LIMIT values to MAX_LIMIT."""
    def replace_limit(match):
        value = int(match.group(1))
        capped = min(value, MAX_LIMIT)
        return f"LIMIT {capped}"

    return re.sub(r"LIMIT\s+(\d+)", replace_limit, sql, flags=re.IGNORECASE)


def _has_outermost_limit(sql: str) -> bool:
    """Check if the outermost query already has a LIMIT clause."""
    stripped = sql.rstrip().rstrip(";").rstrip()
    return bool(re.search(r"LIMIT\s+\d+\s*$", stripped, re.IGNORECASE))


def validate_query(sql: str) -> str:
    """Validate and sanitize a SQL query for safe read-only execution.

    Returns the cleaned SQL string, or raises SecurityError.
    """
    sql = sql.strip()
    if not sql:
        raise SecurityError("Empty query")

    # Reject multiple semicolons (statement stacking)
    if sql.count(";") > 1:
        raise SecurityError("Multiple statements are not allowed")

    # Remove trailing semicolon for parsing
    clean_sql = sql.rstrip(";").strip()

    # Parse with sqlparse
    parsed_statements = sqlparse.parse(clean_sql)
    if len(parsed_statements) != 1:
        raise SecurityError("Only single statements are allowed")

    stmt = parsed_statements[0]
    stmt_type = stmt.get_type()

    # Allow SELECT and UNKNOWN (covers WITH...SELECT CTEs)
    if stmt_type not in ("SELECT", "UNKNOWN"):
        raise SecurityError(f"Only SELECT queries are allowed, got: {stmt_type}")

    # Walk all tokens and check for blocked keywords
    for token in _walk_tokens(stmt):
        if _is_blocked_keyword(token):
            raise SecurityError(
                f"Blocked keyword detected: {token.normalized.upper()}"
            )

    # Cap LIMIT values
    clean_sql = _cap_limits(clean_sql)

    # Append LIMIT if outermost query has none
    if not _has_outermost_limit(clean_sql):
        clean_sql = f"{clean_sql} LIMIT {MAX_LIMIT}"

    return clean_sql
