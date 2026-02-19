from functools import lru_cache
from typing import Optional
import re
from app.db.sqlite import execute_sql, get_engine
from app.text2sql.generator import Qwen3Text2SQLGenerator
from app.text2sql.prompt import build_schema_context, build_text2sql_messages
from app.text2sql.validator import enforce_limit, validate_sql

@lru_cache(maxsize=8)
def _cached_schema_context(database_url: str) -> str:
    return build_schema_context(database_url, include_tables=["stocks"])

def _extract_company_hint(question: str) -> str | None:
    m = re.search(r"(?:target price|price)\s+(?:of|for)\s+(.+?)(?:\s+and\s+|\s*\?|$)", question, flags=re.IGNORECASE)
    if not m:
        return None
    name = m.group(1).strip()
    name = re.sub(r"[^A-Za-z0-9 .&'-]", "", name).strip()
    return name or None

def _fallback_like_sql(name: str) -> str:
    safe = name.replace("'", "''")
    return (
        "SELECT stock_symbol, company_name, target_price, stock_price, sector "
        "FROM stocks "
        f"WHERE lower(company_name) LIKE '%' || lower('{safe}') || '%' "
        f"OR lower(stock_symbol) LIKE '%' || lower('{safe}') || '%' "
        "LIMIT 50;"
    )

def text_to_sql_and_execute(
        question: str,
        database_url: str,
        allowed_tables: Optional[list[str]] = None,
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> tuple[str, list[dict]]:
    schema_context = _cached_schema_context(database_url)
    messages = build_text2sql_messages(question, schema_context)

    gen = Qwen3Text2SQLGenerator(model_name=model_name, max_new_tokens=256, enable_thinking=False)
    sql = gen.generate_sql(messages)

    sql = validate_sql(sql, allowed_tables=allowed_tables or ["stocks"])
    sql = enforce_limit(sql, default_limit=50, max_limit=200)

    engine = get_engine(database_url)
    rows = execute_sql(engine, sql)

    if not rows:
        hint = _extract_company_hint(question)
        if hint:
            sql2 = _fallback_like_sql(hint)
            sql2 = validate_sql(sql2, allowed_tables=allowed_tables or ["stocks"])
            sql2 = enforce_limit(sql2, default_limit=50, max_limit=200)
            rows2 = execute_sql(engine, sql2)
            if rows2:
                return sql2, rows2

    return sql, rows