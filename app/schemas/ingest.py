from typing import Optional
from pydantic import BaseModel, Field

class ChunkMetadata(BaseModel):
    doc_id: str
    source_file: str
    page_start: int
    page_end: int
    chunk_index: int

class IngestPdfRequest(BaseModel):
    pdf_path: str = Field(..., description="Path to a single PDF file")
    persist_dir: str = Field(default="data/chroma")
    collection: str = Field(default="macro_reports")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    max_tokens: int = Field(default=900)
    overlap_tokens: int = Field(default=160)
    min_page_chars: int = Field(default=40)
    boilerplate_freq_threshold: float = Field(default=0.35)

class IngestPdfResult(BaseModel):
    doc_id: str
    pdf_path: str
    source_file: str
    persist_dir: str
    collection: str
    embedding_model: str
    num_pages_total: int
    num_pages_kept: int
    num_chunks: int
    max_tokens: int
    overlap_tokens: int

class IngestCsvRequest(BaseModel):
    csv_path: str = Field(..., description="Path to the CSV file")
    database_url: str | None = Field(default=None, description="Optional override. If omitted, uses DATABASE_URL from .env")
    replace: bool = Field(default=False, description="If true, clears the table before inserting")
    encoding: str = Field(default="utf-8", description="CSV file encoding")
    table_name: str = Field(default="stocks", description="Target table name, currently fixed to stocks")

class IngestCsvResult(BaseModel):
    csv_path: str
    database_url: str
    table_name: str
    rows_in_csv: int
    rows_inserted_or_updated: int
    rows_skipped: int
    sample: list[dict]

class IngestFolderRequest(BaseModel):
    pdf_dir: str = Field(default="data/pdfs")
    persist_dir: str | None = Field(default=None, description="If omitted, uses CHROMA_DIR from .env")
    collection: str = Field(default="macro_reports")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    recursive: bool = Field(default=True)
    force: bool = Field(default=False)
    max_tokens: int = Field(default=900)
    overlap_tokens: int = Field(default=160)
    min_page_chars: int = Field(default=40)
    boilerplate_freq_threshold: float = Field(default=0.35)

class IngestFileDetail(BaseModel):
    pdf_path: str
    source_file: str
    doc_id: str
    status: str
    num_pages_total: int | None = None
    num_pages_kept: int | None = None
    num_chunks: int | None = None
    message: str | None = None

class IngestFolderResult(BaseModel):
    pdf_dir: str
    persist_dir: str
    collection: str
    embedding_model: str
    total_pdfs_found: int
    ingested: int
    skipped: int
    failed: int
    details: list[IngestFileDetail]
    report_path: str | None = None