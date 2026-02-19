import os
from pathlib import Path

import pandas as pd
import pytest

from app.db.sqlite import get_engine, execute_sql
from app.db.schema import create_tables, create_indexes
from app.db.ingest_csv import (
    read_csv_file,
    normalize_stock_columns,
    validate_stock_rows,
    rows_to_stock_payloads,
    bulk_insert_stocks,
)
from app.text2sql.prompt import build_schema_context, build_text2sql_messages
from app.text2sql.generator import Qwen3Text2SQLGenerator, generate_sql_with_constraints
from app.text2sql.validator import validate_sql, enforce_limit

def resolve_excel_path() -> str:
    local = "data/raw_csv/equities.xlsx"
    if os.path.exists(local):
        return local
    raise FileNotFoundError(f"Excel file not found at expected path: {local}")

@pytest.fixture(scope="session")
def excel_df():
    path = resolve_excel_path()
    df = pd.read_excel(path)

    df = df.rename(
        columns={
            "ISIN": "isin",
            "Ticker": "stock_symbol",
            "Sector - Level 1": "sector",
            "Price": "stock_price",
            "Target Price": "target_price",
            "Dividend Yield": "dividend_yield",
        }
    )

    for c in ["stock_price", "target_price", "dividend_yield"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df

@pytest.fixture(scope="session")
def db_url_and_engine(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("demo_queries_db")
    db_path = tmp_dir / "stocks.db"
    url = f"sqlite:///{db_path}"

    engine = get_engine(url)
    create_tables(engine)
    create_indexes(engine)

    excel_path = resolve_excel_path()
    raw_rows, headers = read_csv_file(excel_path, sheet_name=None)

    normalized = normalize_stock_columns(raw_rows, headers)
    validate_stock_rows(normalized)
    payloads = rows_to_stock_payloads(normalized)

    bulk_insert_stocks(engine, payloads, replace=True)

    return url, engine

@pytest.fixture(scope="session")
def schema_context(db_url_and_engine):
    url, _ = db_url_and_engine
    return build_schema_context(url, include_tables=["stocks"])

@pytest.fixture(scope="session")
def sql_generator():
    return Qwen3Text2SQLGenerator(
        model_name="Qwen/Qwen3-0.6B",
        max_new_tokens=256,
        enable_thinking=False,
    )

def print_test_summary(capsys, test_id: int, sql: str, got, expected, passed: bool):
    with capsys.disabled():
        print(f"\n===== TEST {test_id} =====")
        print(f"SQL QUERY GENERATED: {sql}")
        print(f"VALUE FETCHED: {got}")
        print(f"EXPECTED VALUE: {expected}")
        print(f"RESULT: {'PASS' if passed else 'FAIL'}")
        print("===============")

def run_question(
    question: str,
    generator,
    schema_context: str,
    engine,
    required_substrings=None,
    required_regex=None,
):
    messages = build_text2sql_messages(question, schema_context)

    sql = generate_sql_with_constraints(
        gen=generator,
        messages=messages,
        required_substrings=required_substrings,
        required_regex=required_regex,
        max_attempts=3,
    )

    sql = validate_sql(sql, allowed_tables=["stocks"])
    sql = enforce_limit(sql, default_limit=200, max_limit=500)

    rows = execute_sql(engine, sql)
    return sql, rows

def first_value(rows):
    assert rows, "Query returned no rows"
    row = rows[0]
    assert isinstance(row, dict)
    return next(iter(row.values()))

def lower_keys(row: dict) -> dict:
    return {str(k).lower(): v for k, v in row.items()}

@pytest.mark.slow
def test_01_total_row_count(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    expected = int(len(excel_df))

    sql, rows = run_question(
        "How many rows are in the stocks table?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["count", "from stocks"],
    )
    got = int(first_value(rows))

    passed = got == expected
    print_test_summary(capsys, 1, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_02_materials_count(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    expected = int((excel_df["sector"] == "Materials").sum())

    sql, rows = run_question(
        "How many stocks are in the Materials sector?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["count", "materials", "sector"],
    )
    got = int(first_value(rows))

    passed = got == expected
    print_test_summary(capsys, 2, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_03_ko_price(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    ko = excel_df[excel_df["stock_symbol"] == "KO US"].iloc[0]
    expected = float(ko["stock_price"])

    sql, rows = run_question(
        "What is the stock price for KO US?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["stock_price", "ko us"],
    )
    got = float(first_value(rows))

    passed = got == pytest.approx(expected, rel=1e-6, abs=1e-6)
    print_test_summary(capsys, 3, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_04_ko_target_price(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    ko = excel_df[excel_df["stock_symbol"] == "KO US"].iloc[0]
    expected = float(ko["target_price"])

    sql, rows = run_question(
        "What is the target price for KO US?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["target_price", "ko us"],
    )
    got = float(first_value(rows))

    passed = got == pytest.approx(expected, rel=1e-6, abs=1e-6)
    print_test_summary(capsys, 4, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_05_avg_dividend_yield_it_sector(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    expected = float(excel_df.loc[excel_df["sector"] == "Information technology", "dividend_yield"].mean())

    sql, rows = run_question(
        "What is the average dividend yield for the Information technology sector?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["avg", "dividend_yield", "information technology", "sector"],
    )
    got = float(first_value(rows))

    passed = got == pytest.approx(expected, rel=1e-6, abs=1e-6)
    print_test_summary(capsys, 5, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_06_count_non_null_target_price(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    expected = int(excel_df["target_price"].notna().sum())

    sql, rows = run_question(
        "How many stocks have a non null target price?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["count", "target_price", "is not null"],
    )
    got = int(first_value(rows))

    passed = got == expected
    print_test_summary(capsys, 6, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_07_sector_highest_avg_dividend_yield(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    grp = excel_df.groupby("sector", dropna=True)["dividend_yield"].mean()
    expected_sector = str(grp.idxmax())
    expected_avg = float(grp.max())

    sql, rows = run_question(
        "Which sector has the highest average dividend yield? Return sector and the average dividend yield.",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["sector", "avg", "dividend_yield", "group by", "order by", "desc", "limit 1"],
        required_regex=[r"order\s+by\s+.*avg\s*\(\s*dividend_yield\s*\).*desc", r"limit\s+1"],
    )

    row0 = lower_keys(rows[0])
    sector_val = row0.get("sector")
    avg_val = None
    for v in row0.values():
        if isinstance(v, (int, float)):
            avg_val = float(v)
            break

    passed = (sector_val == expected_sector) and (avg_val == pytest.approx(expected_avg, rel=1e-6, abs=1e-6))
    print_test_summary(capsys, 7, sql, (sector_val, avg_val), (expected_sector, expected_avg), passed)
    assert passed

@pytest.mark.slow
def test_08_avg_target_over_price(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    sub = excel_df[excel_df["target_price"].notna() & excel_df["stock_price"].notna()]
    expected = float((sub["target_price"] / sub["stock_price"]).mean())

    sql, rows = run_question(
        "For stocks with both a price and a target price, what is the average target price divided by price?",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["avg", "target_price", "stock_price", "is not null"],
        required_regex=[r"avg\s*\(\s*(?:1\.0\s*\*\s*)?target_price\s*/\s*stock_price\s*\)"],
    )
    got = float(first_value(rows))

    passed = got == pytest.approx(expected, rel=1e-6, abs=1e-6)
    print_test_summary(capsys, 8, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_09_top5_dividend_yield_isin_list(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    top5 = (
        excel_df[["isin", "dividend_yield"]]
        .dropna(subset=["dividend_yield"])
        .sort_values("dividend_yield", ascending=False)
        .head(5)
    )
    expected = [(r["isin"], float(r["dividend_yield"])) for _, r in top5.iterrows()]

    sql, rows = run_question(
        "Show the 5 stocks with the highest dividend yield. Return ISIN and dividend yield.",
        sql_generator,
        schema_context,
        engine,
        required_substrings=["isin", "dividend_yield", "order by", "desc", "limit 5"],
        required_regex=[r"order\s+by\s+dividend_yield\s+desc", r"limit\s+5"],
    )

    got = []
    for r in rows[:5]:
        rr = lower_keys(r)
        got.append((rr.get("isin"), float(rr.get("dividend_yield"))))

    passed = (got == [(e[0], pytest.approx(e[1], rel=1e-6, abs=1e-6)) for e in expected])
    print_test_summary(capsys, 9, sql, got, expected, passed)
    assert passed

@pytest.mark.slow
def test_10_three_cheapest_materials_with_ticker(excel_df, db_url_and_engine, schema_context, sql_generator, capsys):
    _, engine = db_url_and_engine
    sub = excel_df[(excel_df["sector"] == "Materials") & excel_df["stock_symbol"].notna() & excel_df["stock_price"].notna()]
    cheapest = sub.sort_values("stock_price", ascending=True).head(3)[["stock_symbol", "stock_price"]]
    expected = [(r["stock_symbol"], float(r["stock_price"])) for _, r in cheapest.iterrows()]

    sql, rows = run_question(
        "Show the 3 cheapest stocks in the Materials sector that have a ticker. Return ticker and price.",
        sql_generator,
        schema_context,
        engine,
        required_substrings=[
            "stock_symbol",
            "stock_price",
            "sector",
            "materials",
            "stock_symbol is not null",
            "stock_price is not null",
            "order by",
            "asc",
            "limit 3",
        ],
        required_regex=[r"order\s+by\s+stock_price\s+asc", r"limit\s+3"],
    )

    got = []
    for r in rows[:3]:
        rr = lower_keys(r)
        got.append((rr.get("stock_symbol"), float(rr.get("stock_price"))))

    passed = (got == [(e[0], pytest.approx(e[1], rel=1e-6, abs=1e-6)) for e in expected])
    print_test_summary(capsys, 10, sql, got, expected, passed)
    assert passed