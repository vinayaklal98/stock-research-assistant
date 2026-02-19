import argparse

from app.core.config import settings
from app.db.sqlite import get_engine, execute_sql
from app.text2sql.prompt import build_schema_context, build_text2sql_messages
from app.text2sql.generator import Qwen3Text2SQLGenerator
from app.text2sql.validator import validate_sql, enforce_limit

def run_text2sql(question: str, model_name: str) -> dict:
    schema_context = build_schema_context(settings.DATABASE_URL, include_tables=["stocks"])
    messages = build_text2sql_messages(question, schema_context)

    gen = Qwen3Text2SQLGenerator(
        model_name=model_name,
        max_new_tokens=256,
        enable_thinking=False,
    )

    sql = gen.generate_sql(messages)
    sql = validate_sql(sql, allowed_tables=["stocks"])
    sql = enforce_limit(sql, default_limit=50, max_limit=200)

    engine = get_engine(settings.DATABASE_URL)
    rows = execute_sql(engine, sql)

    return {"question": question, "sql": sql, "rows": rows}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    out = run_text2sql(args.question, args.model)

    print("\nGenerated SQL:")
    print(out["sql"])

    print("\nTop rows:")
    for r in out["rows"][: args.top]:
        print(r)

    print(f"\nReturned rows: {len(out['rows'])}")

if __name__ == "__main__":
    main()