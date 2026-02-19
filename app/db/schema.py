from sqlalchemy import Index, inspect, text
from sqlalchemy.engine import Engine

from app.db.models import Base, Stock

def create_tables(engine: Engine) -> None:
    Base.metadata.create_all(bind=engine)

def drop_tables(engine: Engine) -> None:
    Base.metadata.drop_all(bind=engine)

def create_indexes(engine: Engine) -> None:
    """
    SQLAlchemy will create indexes declared as Index(...) only if they are attached to metadata.
    Here we create them explicitly in a safe, idempotent way.
    """
    inspector = inspect(engine)
    existing = {idx["name"] for idx in inspector.get_indexes(Stock.__tablename__)}

    index_specs = [
        ("ix_stocks_stock_symbol", ["stock_symbol"]),
        ("ix_stocks_isin", ["isin"]),
        ("ix_stocks_sector", ["sector"]),
        ("ix_stocks_company_name", ["company_name"]),
    ]

    for name, cols in index_specs:
        if name in existing:
            continue
        idx = Index(name, *[getattr(Stock.__table__.c, c) for c in cols])
        idx.create(bind=engine)

def table_row_count(engine: Engine, table_name: str = "stocks") -> int:
    with engine.connect() as conn:
        res = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
        return int(res.scalar_one())