from typing import Any, Optional

from pydantic import BaseModel, Field

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    collection: Optional[str] = Field(default=None, description="Chroma collection name override")
    include_sources: bool = Field(default=True)
    run_sql: bool = Field(default=True)
    debug: bool = Field(default=False, description="If true, return the final prompt and intermediate data")

class RetrievedChunk(BaseModel):
    text: str
    source_file: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    distance: Optional[float] = None
    similarity: Optional[float] = None
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None

class SqlResult(BaseModel):
    sql: Optional[str] = None
    rows: Optional[list[dict[str, Any]]] = None
    error: Optional[str] = None

class QueryResponse(BaseModel):
    query: str
    answer: str
    retrieved: list[RetrievedChunk]
    sql_result: SqlResult

    debug_prompt: Optional[str] = None
    debug_db_url: Optional[str] = None
    debug_db_row_count: Optional[int] = None
    debug_chroma_dir: Optional[str] = None
    debug_chroma_collection: Optional[str] = None
    debug_chroma_count: Optional[int] = None