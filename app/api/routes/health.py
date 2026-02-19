from fastapi import APIRouter

from app.core.config import settings
from app.db.sqlite import get_engine, execute_sql
from app.rag.chroma_client import get_collection

router = APIRouter(tags=["health"])

@router.get("/health")
def health():
    db_ok = False
    db_row_count = None
    db_error = None

    chroma_ok = False
    chroma_count = None
    chroma_error = None

    try:
        engine = get_engine(settings.DATABASE_URL)
        out = execute_sql(engine, "SELECT COUNT(*) AS n FROM stocks;")
        db_row_count = int(out[0]["n"])
        db_ok = True
    except Exception as e:
        db_error = str(e)

    try:
        col = get_collection(settings.CHROMA_DIR, getattr(settings, "CHROMA_COLLECTION", "macro_reports"))
        chroma_count = int(col.count())
        chroma_ok = True
    except Exception as e:
        chroma_error = str(e)

    ok = db_ok and chroma_ok

    return {
        "status": "ok" if ok else "degraded",
        "database": {
            "ok": db_ok,
            "url": settings.DATABASE_URL,
            "row_count": db_row_count,
            "error": db_error,
        },
        "chroma": {
            "ok": chroma_ok,
            "dir": settings.CHROMA_DIR,
            "collection": getattr(settings, "CHROMA_COLLECTION", "macro_reports"),
            "count": chroma_count,
            "error": chroma_error,
        },
    }