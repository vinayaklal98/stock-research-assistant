from typing import List, Optional

from sqlalchemy import inspect

from app.db.sqlite import get_engine

def build_schema_context(database_url: str, include_tables: Optional[List[str]] = None) -> str:
    """
    Builds a compact schema description string for the LLM.
    """
    engine = get_engine(database_url)
    inspector = inspect(engine)

    tables = inspector.get_table_names()
    if include_tables:
        include = set(include_tables)
        tables = [t for t in tables if t in include]

    lines: list[str] = []
    for t in sorted(tables):
        lines.append(f"TABLE {t}")
        cols = inspector.get_columns(t)
        for c in cols:
            col_name = c["name"]
            col_type = str(c["type"])
            nullable = "NULL" if c.get("nullable", True) else "NOT NULL"
            lines.append(f"  - {col_name} ({col_type}, {nullable})")
        lines.append("")

    return "\n".join(lines).strip()

def build_text2sql_messages(question: str, schema_context: str) -> list[dict]:
    system = (
        "You are a Text-to-SQL assistant for SQLite.\n"
        "Rules:\n"
        "1) Output ONLY a single SQL query, no explanations, no markdown.\n"
        "2) The query MUST be read-only: SELECT or WITH...SELECT.\n"
        "3) Use only the tables and columns that exist in the schema.\n"
        "4) Prefer simple, correct SQL. Avoid unnecessary joins.\n"
        "5) If the question is ambiguous, make a reasonable assumption.\n"
        "6) Do not use PRAGMA, ATTACH, DETACH, CREATE, DROP, INSERT, UPDATE, DELETE.\n"
        "7) When matching company names or tickers, prefer case-insensitive LIKE matching.\n"
        "Example: WHERE company_name LIKE '%Tesla%' OR stock_symbol LIKE '%TSLA%'\n"

    )

    user = (
        "Database schema:\n"
        f"{schema_context}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Return only the SQL query."
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]