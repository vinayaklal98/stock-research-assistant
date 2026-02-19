from fastapi import APIRouter

import os

from app.schemas.query import QueryRequest, QueryResponse, SqlResult
from app.core.config import settings
from app.llm.answer_generator import generate_final_answer
from app.llm.answer_prompt import build_answer_messages, render_messages_as_text
from app.rag.retriever import retrieve_top_k
from app.text2sql.service import text_to_sql_and_execute
from app.db.sqlite import get_engine, execute_sql
from app.rag.chroma_client import get_collection

router = APIRouter(tags=["query"])

@router.post("/query", response_model=QueryResponse)
async def answer_query(payload: QueryRequest) -> QueryResponse:
    question = payload.query.strip()
    collection_name = payload.collection or getattr(settings, "CHROMA_COLLECTION", "macro_reports")

    retrieved = []
    try:
        retrieved = retrieve_top_k(
            query=question,
            persist_dir=settings.CHROMA_DIR,
            collection_name=collection_name,
            embed_model_name=settings.EMBED_MODEL,
            top_k=payload.top_k,
        )
    except Exception:
        retrieved = []

    sql_result = SqlResult(sql=None, rows=None, error=None)
    if payload.run_sql:
        try:
            sql, rows = text_to_sql_and_execute(
                question=question,
                database_url=settings.DATABASE_URL,
                allowed_tables=["stocks"],
                model_name=settings.TEXT2SQL_MODEL,
            )
            sql_result.sql = sql
            sql_result.rows = rows
        except Exception as e:
            sql_result.error = str(e)

    messages = build_answer_messages(
        question=question,
        retrieved_chunks=retrieved,
        sql=sql_result.sql,
        sql_rows=sql_result.rows,
        include_sources=payload.include_sources,
    )

    prompt_text = render_messages_as_text(messages)

    answer = generate_final_answer(messages, model_name=settings.ANSWER_MODEL)

    resp = QueryResponse(
        query=question,
        answer=answer,
        retrieved=retrieved,
        sql_result=sql_result,
    )

    if payload.debug:
        resp.debug_prompt = prompt_text

        resp.debug_db_url = settings.DATABASE_URL
        try:
            engine = get_engine(settings.DATABASE_URL)
            n = execute_sql(engine, "SELECT COUNT(*) AS n FROM stocks;")[0]["n"]
            resp.debug_db_row_count = int(n)
        except Exception:
            resp.debug_db_row_count = None

        resp.debug_chroma_dir = os.path.abspath(settings.CHROMA_DIR)
        resp.debug_chroma_collection = collection_name
        try:
            col = get_collection(settings.CHROMA_DIR, collection_name)
            resp.debug_chroma_count = int(col.count())
        except Exception:
            resp.debug_chroma_count = None

    return resp