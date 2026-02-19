import os

from app.core.config import settings
from app.db.sqlite import get_engine, execute_sql
from app.rag.chroma_client import get_collection
from app.rag.retriever import retrieve_top_k
from app.text2sql.service import text_to_sql_and_execute
from app.llm.answer_prompt import build_answer_messages, render_messages_as_text

def main():
    q = "What is the target price of Tesla and how does it compare to current macro trends?"

    print("DATABASE_URL:", settings.DATABASE_URL)
    print("CHROMA_DIR:", os.path.abspath(settings.CHROMA_DIR))

    engine = get_engine(settings.DATABASE_URL)
    try:
        n = execute_sql(engine, "SELECT COUNT(*) AS n FROM stocks;")[0]["n"]
        print("DB row count:", int(n))
    except Exception as e:
        print("DB count failed:", e)

    col = get_collection(settings.CHROMA_DIR, "macro_reports")
    try:
        print("Chroma count:", int(col.count()))
    except Exception as e:
        print("Chroma count failed:", e)

    print("\nRetrieval preview:")
    chunks = retrieve_top_k(
        query=q,
        persist_dir=settings.CHROMA_DIR,
        collection_name="macro_reports",
        embed_model_name=settings.EMBED_MODEL,
        top_k=3,
    )
    print("Retrieved:", len(chunks))
    for i, c in enumerate(chunks, 1):
        print(f"\nChunk {i} source={c.get('source_file')} pages={c.get('page_start')}-{c.get('page_end')}")
        print((c.get("text") or "")[:400].replace("\n", " "))

    sql, rows = text_to_sql_and_execute(q, settings.DATABASE_URL, allowed_tables=["stocks"], model_name=settings.TEXT2SQL_MODEL)
    print("\nSQL:", sql)
    print("SQL rows:", len(rows))
    print("SQL rows preview:", rows[:3])

    messages = build_answer_messages(
        question=q,
        retrieved_chunks=chunks,
        sql=sql,
        sql_rows=rows,
        include_sources=True,
    )
    print("\nFINAL PROMPT:\n")
    print(render_messages_as_text(messages))

if __name__ == "__main__":
    main()