import csv
import json
import re
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from openpyxl import load_workbook

from app.db.models import Stock
from app.utils.text_cleaning import normalize_column_name

CANONICAL_MAP = {
    "stock_symbol": {"stock_symbol", "symbol", "ticker", "stock", "stock_ticker"},
    "company_name": {"company_name", "company", "name", "companyname"},
    "isin": {"isin"},
    "sector": {"sector", "industry", "gics_sector"},
    "stock_price": {"stock_price", "price", "last_price", "current_price", "stockprice"},
    "target_price": {"target_price", "target", "price_target", "targetprice"},
    "dividend_yield": {"dividend_yield", "div_yield", "dividend", "yield", "dividendyield"},
    "sector": {"sector", "industry", "gics_sector", "sector_level_1"}
}

def _read_csv_with_fallback_encodings(
    csv_path: str,
    encoding: str = "utf-8",
) -> Tuple[List[Dict[str, Any]], List[str]]:
    encodings_to_try = []
    if encoding:
        encodings_to_try.append(encoding)

    for enc in ["utf-8-sig", "cp1252", "latin1"]:
        if enc not in encodings_to_try:
            encodings_to_try.append(enc)

    last_err: Exception | None = None

    for enc in encodings_to_try:
        try:
            with open(csv_path, "r", encoding=enc, newline="") as f:
                sample = f.read(4096)
                f.seek(0)

                try:
                    dialect = csv.Sniffer().sniff(sample)
                except Exception:
                    dialect = csv.excel

                reader = csv.DictReader(f, dialect=dialect)
                rows = [dict(r) for r in reader]
                headers = list(reader.fieldnames or [])
                return rows, headers
        except Exception as e:
            last_err = e

    raise last_err if last_err else ValueError("Failed to read CSV file with all fallback encodings.")

def _read_xlsx(
    xlsx_path: str,
    sheet_name: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    wb = load_workbook(filename=xlsx_path, read_only=True, data_only=True)

    if sheet_name:
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet '{sheet_name}' not found. Available: {wb.sheetnames}")
        ws = wb[sheet_name]
    else:
        ws = wb.active

    rows_iter = ws.iter_rows(values_only=True)

    try:
        header_row = next(rows_iter)
    except StopIteration:
        return [], []

    headers = [str(h).strip() if h is not None else "" for h in header_row]
    if not any(headers):
        return [], []

    out_rows: List[Dict[str, Any]] = []
    for row in rows_iter:
        if row is None:
            continue

        record: Dict[str, Any] = {}
        empty = True
        for h, v in zip(headers, row):
            if h == "":
                continue
            if v is not None and str(v).strip() != "":
                empty = False
            record[h] = v
        if not empty:
            out_rows.append(record)

    return out_rows, headers

def read_csv_file(
    csv_path: str,
    encoding: str = "utf-8",
    sheet_name: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    ext = Path(csv_path).suffix.lower()

    if ext in {".xlsx"}:
        return _read_xlsx(csv_path, sheet_name=sheet_name)

    if ext in {".csv", ".txt"}:
        return _read_csv_with_fallback_encodings(csv_path, encoding=encoding)

    raise ValueError(f"Unsupported input type '{ext}'. Use .csv or .xlsx.")

def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    s = str(value).strip()
    if not s:
        return None

    s = s.replace(",", "")
    s = s.replace("€", "").replace("$", "").replace("£", "")
    s = s.replace("%", "")

    s = re.sub(r"[^\d\.\-]", "", s)
    if s in {"", "-", ".", "-."}:
        return None

    try:
        return float(s)
    except ValueError:
        return None

def normalize_stock_columns(rows: List[Dict[str, str]], headers: List[str]) -> List[Dict[str, Any]]:
    """
    Produces dicts with canonical keys plus extra fields merged into extra_json later.
    Unknown columns are kept in an extras dict so nothing is lost.
    """
    normalized_headers = [normalize_column_name(h) for h in headers]

    header_to_canonical: Dict[str, str] = {}

    for raw_h, norm_h in zip(headers, normalized_headers):
        assigned = None
        for canonical, aliases in CANONICAL_MAP.items():
            if norm_h in aliases:
                assigned = canonical
                break
        if assigned:
            header_to_canonical[raw_h] = assigned

    out: List[Dict[str, Any]] = []
    for r in rows:
        canonical_row: Dict[str, Any] = {}
        extras: Dict[str, Any] = {}

        for raw_k, raw_v in r.items():
            k = raw_k
            v = raw_v.strip() if isinstance(raw_v, str) else raw_v

            if k in header_to_canonical:
                canonical_key = header_to_canonical[k]
                canonical_row[canonical_key] = v
            else:
                extras[normalize_column_name(k)] = v

        canonical_row["extra"] = extras
        out.append(canonical_row)

    return out

def validate_stock_rows(rows: List[Dict[str, Any]]) -> None:
    """
    Minimal validation for usability.
    At least one identifier should exist per row: isin or stock_symbol or company_name.
    """
    if not rows:
        raise ValueError("CSV contains no data rows.")

    for i, r in enumerate(rows):
        isin = (r.get("isin") or "").strip() if isinstance(r.get("isin"), str) else r.get("isin")
        sym = (r.get("stock_symbol") or "").strip() if isinstance(r.get("stock_symbol"), str) else r.get("stock_symbol")
        name = (r.get("company_name") or "").strip() if isinstance(r.get("company_name"), str) else r.get("company_name")

        if not (isin or sym or name):
            raise ValueError(f"Row {i} has no identifier fields (isin, stock_symbol, company_name).")

def _json_safe(v):
    if isinstance(v, (datetime, date)):
        return v.isoformat()
    return v

def rows_to_stock_payloads(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Converts normalized rows to payloads ready for DB insert/upsert.
    """
    payloads: List[Dict[str, Any]] = []
    for r in rows:
        extra = r.get("extra") or {}
        payload = {
            "stock_symbol": (r.get("stock_symbol") or None),
            "company_name": (r.get("company_name") or None),
            "isin": (r.get("isin") or None),
            "sector": (r.get("sector") or None),
            "stock_price": _parse_float(r.get("stock_price")),
            "target_price": _parse_float(r.get("target_price")),
            "dividend_yield": _parse_float(r.get("dividend_yield")),
            "extra_json": json.dumps(extra, ensure_ascii=False, default=_json_safe) if extra else None,
            "updated_at": datetime.utcnow(),
        }
        payloads.append(payload)
    return payloads

def bulk_insert_stocks(engine: Engine, payloads: list[dict], replace: bool = False) -> tuple[int, int]:
    if not payloads:
        return 0, 0

    inserted_or_updated = 0
    skipped = 0

    with Session(engine) as session:
        if replace:
            session.execute(text("DELETE FROM stocks"))
            session.commit()

        for p in payloads:
            key_isin = (p.get("isin") or "").strip() if isinstance(p.get("isin"), str) else p.get("isin")
            key_sym = (p.get("stock_symbol") or "").strip() if isinstance(p.get("stock_symbol"), str) else p.get("stock_symbol")
            key_name = (p.get("company_name") or "").strip() if isinstance(p.get("company_name"), str) else p.get("company_name")

            if not (key_isin or key_sym or key_name):
                skipped += 1
                continue

            existing = None

            if key_isin:
                existing = session.execute(
                    select(Stock).where(Stock.isin == key_isin)
                ).scalars().first()

            if existing is None and (not key_isin) and key_sym:
                existing = session.execute(
                    select(Stock).where(Stock.stock_symbol == key_sym)
                ).scalars().first()

            if existing is None and (not key_isin) and (not key_sym) and key_name:
                existing = session.execute(
                    select(Stock).where(Stock.company_name == key_name)
                ).scalars().first()

            if existing:
                for k, v in p.items():
                    setattr(existing, k, v)
                inserted_or_updated += 1
            else:
                session.add(Stock(**p))
                inserted_or_updated += 1

        session.commit()

    return inserted_or_updated, skipped

def sample_rows(engine: Engine, limit: int = 3) -> List[Dict[str, Any]]:
    with Session(engine) as session:
        stocks = session.execute(select(Stock).limit(limit)).scalars().all()
        out: List[Dict[str, Any]] = []
        for s in stocks:
            out.append(
                {
                    "stock_symbol": s.stock_symbol,
                    "company_name": s.company_name,
                    "isin": s.isin,
                    "sector": s.sector,
                    "stock_price": s.stock_price,
                    "target_price": s.target_price,
                    "dividend_yield": s.dividend_yield,
                }
            )
        return out