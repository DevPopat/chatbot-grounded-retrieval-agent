"""Read-only SQLite database layer."""

import sqlite3

from src.config import DB_PATH, QUERY_TIMEOUT_SECONDS
from src.sql_security import validate_query, SecurityError


def get_connection() -> sqlite3.Connection:
    """Create a read-only SQLite connection."""
    conn = sqlite3.connect(
        f"file:{DB_PATH}?mode=ro",
        uri=True,
        timeout=QUERY_TIMEOUT_SECONDS,
    )
    conn.row_factory = sqlite3.Row
    return conn


def execute_query(sql: str) -> list[dict] | str:
    """Validate and execute a SQL query, returning rows as list of dicts.

    Returns an error string (not an exception) on failure so tools
    always return a result to the LLM.
    """
    try:
        clean_sql = validate_query(sql)
    except SecurityError as e:
        return f"SECURITY ERROR: {e}"

    try:
        conn = get_connection()
        try:
            cursor = conn.execute(clean_sql)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()
    except sqlite3.OperationalError as e:
        return f"SQL ERROR: {e}"
    except Exception as e:
        return f"ERROR: {e}"
