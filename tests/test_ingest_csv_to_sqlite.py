import csv
from pathlib import Path
from typing import Set

from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from app.db.ingest_csv import (
    read_csv_file,
    normalize_stock_columns,
    validate_stock_rows,
    rows_to_stock_payloads,
    bulk_insert_stocks,
)
from app.db.models import Stock
from app.db.schema import create_tables, create_indexes, table_row_count
from app.db.sqlite import get_engine

def write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for r in rows:
            w.writerow(r)

def _sqlite_unique_index_columns(engine, table: str) -> list[Set[str]]:
    """
    SQLite sometimes reports UNIQUE constraints as UNIQUE indexes.
    This helper inspects PRAGMA index_list/index_info and returns sets of columns
    for UNIQUE indexes on the table.
    """
    uniques: list[Set[str]] = []
    with engine.connect() as conn:
        idx_list = conn.execute(text(f"PRAGMA index_list('{table}')")).fetchall()
        for row in idx_list:
            # row fields: seq, name, unique, origin, partial
            idx_name = row[1]
            is_unique = bool(row[2])
            if not is_unique:
                continue
            cols = conn.execute(text(f"PRAGMA index_info('{idx_name}')")).fetchall()
            colnames = {c[2] for c in cols}  # c fields: seqno, cid, name
            if colnames:
                uniques.append(colnames)
    return uniques

def test_schema_is_correct(tmp_path: Path) -> None:
    db_path = tmp_path / "stocks.db"
    engine = get_engine(f"sqlite:///{db_path}")

    create_tables(engine)
    create_indexes(engine)

    inspector = inspect(engine)

    cols = inspector.get_columns("stocks")
    col_names = {c["name"] for c in cols}

    expected_cols = {
        "id",
        "stock_symbol",
        "company_name",
        "isin",
        "sector",
        "stock_price",
        "target_price",
        "dividend_yield",
        "extra_json",
        "created_at",
        "updated_at",
    }
    assert expected_cols.issubset(col_names)

    # Check non-unique indexes (created by create_indexes)
    idx_names = {i["name"] for i in inspector.get_indexes("stocks")}
    assert "ix_stocks_stock_symbol" in idx_names
    assert "ix_stocks_isin" in idx_names
    assert "ix_stocks_sector" in idx_names
    assert "ix_stocks_company_name" in idx_names

    # Check uniqueness for ISIN and stock_symbol (constraint or unique index)
    unique_sets = []
    try:
        uqs = inspector.get_unique_constraints("stocks")
        unique_sets = [{*uq.get("column_names", [])} for uq in uqs if uq.get("column_names")]
    except Exception:
        unique_sets = []

    if not unique_sets:
        unique_sets = _sqlite_unique_index_columns(engine, "stocks")

    assert any({"isin"} == s for s in unique_sets)
    assert any({"stock_symbol"} == s for s in unique_sets)

def test_ingest_inserts_expected_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "equities.csv"
    headers = ["Stock Symbol", "Company Name", "ISIN", "Sector", "Stock Price", "Target Price", "Dividend Yield"]
    rows = [
        ["TSLA", "Tesla Inc", "US88160R1014", "Automotive", "200.5", "250.0", "0.0"],
        ["AAPL", "Apple Inc", "US0378331005", "Technology", "190.1", "210.0", "0.6"],
    ]
    write_csv(csv_path, headers, rows)

    db_path = tmp_path / "stocks.db"
    engine = get_engine(f"sqlite:///{db_path}")
    create_tables(engine)
    create_indexes(engine)

    raw_rows, hdrs = read_csv_file(str(csv_path), encoding="utf-8")
    normalized = normalize_stock_columns(raw_rows, hdrs)
    validate_stock_rows(normalized)
    payloads = rows_to_stock_payloads(normalized)

    inserted, skipped = bulk_insert_stocks(engine, payloads, replace=True)

    assert skipped == 0
    assert inserted == 2
    assert table_row_count(engine, "stocks") == 2

    with Session(engine) as session:
        tsla = session.execute(select(Stock).where(Stock.stock_symbol == "TSLA")).scalars().first()
        assert tsla is not None
        assert tsla.isin == "US88160R1014"
        assert tsla.stock_price == 200.5
        assert tsla.target_price == 250.0
        assert tsla.dividend_yield == 0.0

def test_ingest_upsert_updates_without_duplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "stocks.db"
    engine = get_engine(f"sqlite:///{db_path}")
    create_tables(engine)
    create_indexes(engine)

    # First insert
    payloads_1 = rows_to_stock_payloads(
        [
            {
                "stock_symbol": "TSLA",
                "company_name": "Tesla Inc",
                "isin": "US88160R1014",
                "sector": "Automotive",
                "stock_price": "200.5",
                "target_price": "250.0",
                "dividend_yield": "0.0",
                "extra": {},
            }
        ]
    )
    inserted1, skipped1 = bulk_insert_stocks(engine, payloads_1, replace=True)
    assert inserted1 == 1
    assert skipped1 == 0
    assert table_row_count(engine, "stocks") == 1

    # Upsert same ISIN with updated values
    payloads_2 = rows_to_stock_payloads(
        [
            {
                "stock_symbol": "TSLA",
                "company_name": "Tesla Inc",
                "isin": "US88160R1014",
                "sector": "Automotive",
                "stock_price": "205.0",
                "target_price": "260.0",
                "dividend_yield": "0.0",
                "extra": {},
            }
        ]
    )
    inserted2, skipped2 = bulk_insert_stocks(engine, payloads_2, replace=False)
    assert inserted2 == 1
    assert skipped2 == 0

    # Still only one row, updated values
    assert table_row_count(engine, "stocks") == 1

    with Session(engine) as session:
        row = session.execute(select(Stock).where(Stock.isin == "US88160R1014")).scalars().first()
        assert row is not None
        assert row.stock_price == 205.0
        assert row.target_price == 260.0