from datetime import datetime
from typing import Optional

from sqlalchemy import DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    pass

class Stock(Base):
    __tablename__ = "stocks"

    __table_args__ = (
        UniqueConstraint("isin", name="uq_stocks_isin"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    stock_symbol: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    company_name: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    isin: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    sector: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)

    stock_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    dividend_yield: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    extra_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

def get_base():
    return Base

def define_stocks_model():
    return Stock