import os
import argparse

from app.core.config import settings
from app.db.sqlite import get_engine
from app.db.schema import create_tables, create_indexes, table_row_count
from app.db.ingest_csv import read_csv_file, normalize_stock_columns, validate_stock_rows, rows_to_stock_payloads, bulk_insert_stocks,sample_rows
from app.schemas.ingest import IngestCsvResult

def resolve_default_csv_path() -> str:
    local = "data/raw_csv/equities.xlsx"
    if os.path.exists(local):
        return local
    return local

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=resolve_default_csv_path(), help="Path to CSV file")
    parser.add_argument("--database-url", type=str, default=settings.DATABASE_URL, help="SQLAlchemy database URL")
    parser.add_argument("--replace", action="store_true", help="Clear table before inserting")
    parser.add_argument("--encoding", type=str, default="utf-8", help="CSV encoding")
    parser.add_argument("--sheet", type=str, default=None, help="Sheet name for Excel files")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV not found at: {args.csv}")

    engine = get_engine(args.database_url)
    create_tables(engine)
    create_indexes(engine)

    raw_rows, headers = read_csv_file(args.csv, encoding=args.encoding, sheet_name=args.sheet)
    rows_in_csv = len(raw_rows)

    normalized = normalize_stock_columns(raw_rows, headers)
    validate_stock_rows(normalized)
    payloads = rows_to_stock_payloads(normalized)

    inserted_or_updated, skipped = bulk_insert_stocks(engine, payloads, replace=args.replace)
    total_in_db = table_row_count(engine, "stocks")

    result = IngestCsvResult(
        csv_path=args.csv,
        database_url=args.database_url,
        table_name="stocks",
        rows_in_csv=rows_in_csv,
        rows_inserted_or_updated=inserted_or_updated,
        rows_skipped=skipped,
        sample=sample_rows(engine, limit=3),
    )

    print(f"Rows in DB after ingest: {total_in_db}")
    print(result.model_dump_json(indent=2))

if __name__ == "__main__":
    main()