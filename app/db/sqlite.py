from typing import Any, Dict, List

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _normalize_sqlite_url(database_url: str) -> str:
    if not database_url.startswith("sqlite:///"):
        return database_url

    raw_path = database_url.replace("sqlite:///", "", 1)
    p = Path(raw_path)

    if not p.is_absolute():
        p = (_PROJECT_ROOT / p).resolve()

    return "sqlite:///" + p.as_posix()

def get_engine(database_url: str) -> Engine:
    database_url = _normalize_sqlite_url(database_url)
    return create_engine(database_url, future=True)

def get_session_factory(engine: Engine):
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

def execute_sql(engine: Engine, sql: str) -> List[Dict[str, Any]]:
    """
    Executes a read-only SQL query and returns rows as list[dict].
    """
    with engine.connect() as conn:
        res = conn.execute(text(sql))
        rows = res.fetchall()
        keys = list(res.keys())
        return [dict(zip(keys, row)) for row in rows]