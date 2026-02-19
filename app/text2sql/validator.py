import re
from typing import List, Optional

_DISALLOWED = {
    "insert", "update", "delete", "drop", "alter", "create",
    "pragma", "attach", "detach", "reindex", "vacuum",
    "begin", "commit", "rollback",
}

_SQL_START_RE = re.compile(r"^\s*(select|with)\b", flags=re.IGNORECASE)
_MULTI_STMT_RE = re.compile(r";\s*\S", flags=re.DOTALL)  # semicolon followed by more tokens

def _normalize_sql(sql: str) -> str:
    s = (sql or "").strip()
    s = re.sub(r"\s+", " ", s)
    if not s.endswith(";"):
        s += ";"
    return s

def _extract_table_tokens(sql: str) -> List[str]:
    """
    Best-effort table extraction from FROM/JOIN.
    Handles basic patterns: FROM table, JOIN table, FROM "table".
    """
    tokens = []
    for m in re.finditer(r'\b(from|join)\s+([`"\[]?)([A-Za-z_]\w*)([`"\]]?)', sql, flags=re.IGNORECASE):
        tokens.append(m.group(3))
    return tokens

def validate_sql(sql: str, allowed_tables: Optional[List[str]] = None) -> str:
    s = _normalize_sql(sql)

    if not _SQL_START_RE.search(s):
        raise ValueError("SQL must start with SELECT or WITH.")

    if _MULTI_STMT_RE.search(s[:-1]):  # ignore final trailing semicolon
        raise ValueError("Multiple SQL statements are not allowed.")

    lower = s.lower()
    for kw in _DISALLOWED:
        if re.search(rf"\b{re.escape(kw)}\b", lower):
            raise ValueError(f"Disallowed SQL keyword detected: {kw}")

    if allowed_tables:
        allowed = set(allowed_tables)
        used = set(_extract_table_tokens(s))
        if used and not used.issubset(allowed):
            raise ValueError(f"Query references disallowed tables: {sorted(used - allowed)}")

    return s

def enforce_limit(sql: str, default_limit: int = 50, max_limit: int = 200) -> str:
    """
    Ensures a LIMIT exists. If present and too large, clamp it.
    """
    s = _normalize_sql(sql).rstrip(";")

    m = re.search(r"\blimit\s+(\d+)\b", s, flags=re.IGNORECASE)
    if not m:
        return f"{s} LIMIT {default_limit};"

    val = int(m.group(1))
    if val > max_limit:
        s = re.sub(r"\blimit\s+\d+\b", f"LIMIT {max_limit}", s, flags=re.IGNORECASE)

    return s.rstrip(";") + ";"