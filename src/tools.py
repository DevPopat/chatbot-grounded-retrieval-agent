"""LangChain tool definitions for the chatbot agent."""

import json
import re

from langchain_core.tools import tool

from src.config import MAX_LIMIT
from src.db import execute_query, get_connection
from src.sql_security import validate_query, SecurityError


def _auto_quote_hyphenated(match_expr: str) -> str:
    """Wrap hyphenated identifiers in double quotes for FTS5 compatibility.

    FTS5's default tokenizer splits on hyphens, but its query parser treats a
    bare hyphenated token like SI-SCHEMA-REG as `SI - SCHEMA - REG`, where
    SCHEMA is parsed as a column filter and fails with "no such column: SCHEMA".
    Quoting the token makes FTS5 treat it as a phrase of the split subtokens.
    """
    placeholders: list[str] = []

    def _save(m: re.Match) -> str:
        placeholders.append(m.group(0))
        return f"\x00Q{len(placeholders) - 1}\x00"

    expr = re.sub(r'"[^"]*"', _save, match_expr)
    expr = re.sub(
        r"\b([A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)+)\b",
        r'"\1"',
        expr,
    )
    for i, saved in enumerate(placeholders):
        expr = expr.replace(f"\x00Q{i}\x00", saved)
    return expr


@tool
def execute_sql(query: str) -> str:
    """Execute a read-only SQL query against the Northstar Signal database.

    Use this for structured/analytical questions: filters, aggregations, joins,
    counting, grouping. Write standard SQLite SQL. Only SELECT and WITH...SELECT
    (CTEs) are allowed. LIMIT is capped at 50.

    Args:
        query: A SQL SELECT statement.

    Returns:
        Query results as JSON, or an error message.
    """
    result = execute_query(query)
    if isinstance(result, str):
        return result
    if not result:
        return "Query returned 0 rows."
    return json.dumps(result, indent=2, default=str)


@tool
def fts_search(
    match_expression: str,
    filters: str = "",
    limit: int = 10,
) -> str:
    """Search artifact content using full-text search (FTS5).

    Use this for content/narrative questions: finding mentions, discussions,
    what was said about a topic, specific details in calls/tickets/docs.

    FTS5 syntax: AND, OR, NOT, "exact phrase", prefix*.
    Column filters: title:word, summary:word, content_text:word.

    Args:
        match_expression: FTS5 MATCH expression (e.g., 'schema AND compatibility',
            '"approval bypass"', 'taxonomy OR search').
        filters: Optional SQL WHERE clause for pre-filtering, applied to the
            artifacts table aliased as 'a' (e.g., "a.artifact_type = 'customer_call'",
            "a.customer_id = 'cust_123'"). Leave empty for no filter.
        limit: Max results to return (default 10, max 50).

    Returns:
        Ranked list of matching artifacts with snippets, or an error message.
    """
    limit = min(max(1, limit), MAX_LIMIT)
    match_expression = _auto_quote_hyphenated(match_expression)

    where_clause = ""
    if filters:
        # Validate the filter clause by wrapping it in a dummy SELECT
        try:
            validate_query(f"SELECT 1 FROM artifacts a WHERE {filters}")
        except SecurityError as e:
            return f"SECURITY ERROR in filters: {e}"
        where_clause = f"AND {filters}"

    sql = f"""
        SELECT a.artifact_id, a.artifact_type, a.title, a.customer_id,
               snippet(artifacts_fts, 3, '<<', '>>', ' ... ', 12) AS preview,
               bm25(artifacts_fts) AS relevance_score
        FROM artifacts_fts
        JOIN artifacts a ON a.artifact_id = artifacts_fts.artifact_id
        WHERE artifacts_fts MATCH ?
        {where_clause}
        ORDER BY relevance_score
        LIMIT {limit}
    """

    try:
        conn = get_connection()
        try:
            cursor = conn.execute(sql, (match_expression,))
            rows = [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()
    except Exception as e:
        return f"FTS ERROR: {e}"

    if not rows:
        return "No matching artifacts found."

    results = []
    for row in rows:
        results.append(
            f"[{row['artifact_type']}] {row['title']} "
            f"(artifact_id: {row['artifact_id']}, customer: {row['customer_id']}, "
            f"score: {row['relevance_score']:.4f})\n"
            f"  Preview: {row['preview']}"
        )
    return "\n\n".join(results)


@tool
def get_artifact_content(artifact_id: str) -> str:
    """Fetch the full content of a specific artifact by its ID.

    Use this to read the complete text of an artifact after finding it via
    fts_search or execute_sql. FTS snippets are only ~12 words — this tool
    returns the entire document which contains the specific details needed
    to answer questions (exact dates, procedures, CLI commands, field mappings,
    action items, etc.).

    Args:
        artifact_id: The artifact ID (e.g., 'art_xxx').

    Returns:
        Full artifact content with metadata, or an error message.
    """
    result = execute_query(
        f"SELECT artifact_id, artifact_type, title, customer_id, content_text "
        f"FROM artifacts WHERE artifact_id = '{artifact_id}'"
    )
    if isinstance(result, str):
        return result
    if not result:
        return f"No artifact found with ID: {artifact_id}"
    row = result[0]
    return (
        f"Title: {row['title']}\n"
        f"Type: {row['artifact_type']}\n"
        f"Customer: {row['customer_id']}\n\n"
        f"{row['content_text']}"
    )
