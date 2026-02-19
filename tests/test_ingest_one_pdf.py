import math
from pathlib import Path

import pytest

from app.rag.pdf_loader import read_pdf_pages
from app.rag.chunking import chunk_pages, Chunk
from app.rag.chroma_client import get_collection, upsert_chunks, query_collection

def make_tiny_pdf(path: Path, lines: list[str]) -> None:
    """
    Creates a small PDF for tests.
    reportlab is commonly available; if not, add it to requirements for testing.
    """
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter

    c = canvas.Canvas(str(path), pagesize=letter)
    y = 750
    for ln in lines:
        c.drawString(72, y, ln)
        y -= 14
    c.showPage()
    c.save()

def unit_vector_from_text(text: str, dim: int = 8) -> list[float]:
    """
    Deterministic tiny embedding for tests, no ML downloads.
    """
    acc = [0.0] * dim
    for i, ch in enumerate(text.encode("utf-8")):
        acc[i % dim] += float(ch)
    norm = math.sqrt(sum(v * v for v in acc)) or 1.0
    return [v / norm for v in acc]

def test_pdf_loader_reads_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    make_tiny_pdf(pdf_path, ["Hello macro world", "Inflation is discussed here"])

    pages = read_pdf_pages(str(pdf_path))
    assert len(pages) >= 1
    assert pages[0][0] == 1
    assert "Hello" in pages[0][1] or "Inflation" in pages[0][1]

def test_chunking_produces_chunks_and_metadata() -> None:
    pages = [
        (1, "Section A\n\nThis is a paragraph about inflation and growth."),
        (2, "More discussion about rates.\n\nSecond paragraph with risks."),
    ]
    chunks = chunk_pages(pages, doc_id="doc123", source_file="file.pdf", max_tokens=80, overlap_tokens=10)

    assert len(chunks) >= 1
    assert isinstance(chunks[0], Chunk)
    assert chunks[0].metadata["doc_id"] == "doc123"
    assert chunks[0].metadata["source_file"] == "file.pdf"
    assert "page_start" in chunks[0].metadata
    assert "page_end" in chunks[0].metadata
    assert chunks[0].text.strip()

def test_chroma_upsert_and_query(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma"
    collection = get_collection(str(persist_dir), "test_collection")

    chunks = [
        Chunk(chunk_id="c1", text="inflation outlook and rates", metadata={"doc_id": "d", "source_file": "f", "page_start": 1, "page_end": 1, "chunk_index": 0}),
        Chunk(chunk_id="c2", text="equity market strategy and valuation", metadata={"doc_id": "d", "source_file": "f", "page_start": 2, "page_end": 2, "chunk_index": 1}),
    ]
    embeddings = [unit_vector_from_text(c.text) for c in chunks]
    upsert_chunks(collection, chunks, embeddings)

    q = unit_vector_from_text("inflation rates")
    res = query_collection(collection, [q], k=2)

    docs = res["documents"][0]
    assert len(docs) == 2
    assert "inflation" in docs[0].lower() or "rates" in docs[0].lower()