import json
from typing import Any, Dict, List, Optional

def _format_sources(chunks: List[Dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, c in enumerate(chunks, start=1):
        src = c.get("source_file") or "unknown"
        ps = c.get("page_start")
        pe = c.get("page_end")
        page_part = ""
        if ps is not None and pe is not None:
            page_part = f" pages {ps}-{pe}"
        elif ps is not None:
            page_part = f" page {ps}"
        lines.append(f"[{idx}] {src}{page_part}")
    return "\n".join(lines)

def build_answer_messages(
    question: str,
    retrieved_chunks: List[Dict[str, Any]],
    sql: Optional[str],
    sql_rows: Optional[List[dict]],
    include_sources: bool = True,
) -> list[dict]:
    system = (
        "You are a financial research assistant.\n"
        "You will answer using two inputs:\n"
        "1) Retrieved macro and strategy text snippets.\n"
        "2) Structured stock data rows from SQL.\n"
        "Follow these rules:\n"
        "Write a clear, professional answer.\n"
        "If structured data contains a direct numeric value requested, state it.\n"
        "Then connect it to macro context from the retrieved snippets.\n"
        "Do not invent numbers.\n"
        "If something is missing, say what is missing.\n"
        "If sources are provided, add a short Sources section listing the snippet sources.\n"
        "SQL_ROWS are the results returned by executing the SQL against the database.\n"
        "If a requested numeric field is null, say it is not available in the dataset, then use any available related fields (like stock_price) and still answer the macro comparison using retrieved snippets.\n"
        "EXAMPLE QUERY:\n"
        "What is the target price of Tesla and how does it compare to current macro trends?\n\n"
        "EXPECTED ANSWER:\n"
        "The target price of Tesla is 35.2. According to the latest macroeconomic report, the market is "
        "experiencing a period of high inflation, which may impact growth stocks like Tesla."
        "Here we use the target_price field from SQL_ROWS to get the numeric value, and then connect it to macro trends using the retrieved snippets. If target_price was null, we would say 'The target price of Tesla is not available in the dataset' and then still answer the macro comparison based on the retrieved snippets."
        "If the result from SQL is not none means has values we shoudl definitely use it to answer the question, even if the question does not explicitly ask for that field. For example, if the SQL returns a stock_price but target_price is null, we can say 'The target price of Tesla is not available in the dataset, but its current stock price is 28.5. According to the latest macroeconomic report...' and then connect to macro trends using the retrieved snippets."

    )

    snippets_text = "\n\n".join(
        [f"SNIPPET {i+1}:\n{c.get('text','')}" for i, c in enumerate(retrieved_chunks)]
    )

    sql_block = "SQL: (not run)\nSQL_ROWS: (none)"
    if sql:
        sql_block = f"SQL:\n{sql}\n\nSQL_ROWS:\n{json.dumps(sql_rows or [], ensure_ascii=False, indent=2, default=str)}"

    sources_block = ""
    if include_sources and retrieved_chunks:
        sources_block = "\n\nSOURCES:\n" + _format_sources(retrieved_chunks)

    user = (
        f"USER QUESTION:\n{question}\n\n"
        f"RETRIEVED TEXT SNIPPETS:\n{snippets_text if snippets_text else '(none)'}\n\n"
        f"{sql_block}"
        f"{sources_block}"
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def render_messages_as_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        role = m.get("role", "unknown").upper()
        content = m.get("content", "")
        parts.append(f"----- {role} -----\n{content}")
    return "\n\n".join(parts)