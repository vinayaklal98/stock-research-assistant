import os
import argparse

from app.core.config import settings
from app.rag.pdf_loader import read_pdf_pages
from app.utils.text_cleaning import remove_repeated_boilerplate, drop_empty_pages
from app.utils.file_hashing import stable_doc_id_from_file
from app.rag.chunking import chunk_pages
from app.rag.embedder import load_embedder, embed_texts
from app.rag.chroma_client import get_collection, upsert_chunks, query_collection
from app.schemas.ingest import IngestPdfResult

def resolve_default_pdf_path() -> str:
    local = "data/pdfs/bii-global-outlook-2025-en-ca.pdf"
    if os.path.exists(local):
        return local
    raise FileNotFoundError(f"Default PDF not found at: {local}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=str, default=resolve_default_pdf_path(), help="Path to a single PDF file")
    parser.add_argument("--persist-dir", type=str,default=settings.CHROMA_DIR, help="ChromaDB persistence directory")
    parser.add_argument("--collection", type=str, default="macro_reports", help="Chroma collection name")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-small-en-v1.5", help="Embedding model")
    parser.add_argument("--max-tokens", type=int, default=900, help="Chunk size (tokens, approx if no tiktoken)")
    parser.add_argument("--overlap-tokens", type=int, default=160, help="Chunk overlap tokens (approx if no tiktoken)")
    parser.add_argument("--min-page-chars", type=int, default=40, help="Drop pages with less text than this")
    parser.add_argument("--boilerplate-threshold", type=float, default=0.35, help="Repeated header/footer threshold")
    parser.add_argument("--verify", type=str, default="inflation outlook and growth risks", help="Verification query")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        raise FileNotFoundError(f"PDF not found at: {args.pdf}")

    doc_id = stable_doc_id_from_file(args.pdf, length=16)
    source_file = os.path.basename(args.pdf)

    pages = read_pdf_pages(args.pdf)
    num_pages_total = len(pages)

    pages = remove_repeated_boilerplate(pages, freq_threshold=args.boilerplate_threshold)
    pages = drop_empty_pages(pages, min_chars=args.min_page_chars)
    num_pages_kept = len(pages)

    chunks = chunk_pages(
        pages=pages,
        doc_id=doc_id,
        source_file=source_file,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    if not chunks:
        raise RuntimeError("No chunks produced. Check PDF extraction, cleaning thresholds, and chunk settings.")

    model = load_embedder(args.embed_model)
    embeddings = embed_texts(model, [c.text for c in chunks], batch_size=32)

    collection = get_collection(args.persist_dir, args.collection)
    upsert_chunks(collection, chunks, embeddings)

    q_emb = model.encode([args.verify], normalize_embeddings=True).tolist()
    res = query_collection(collection, q_emb, k=5)

    print("\nTop matches:")
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    for i in range(min(5, len(docs))):
        meta = metas[i] if i < len(metas) else {}
        dist = dists[i] if i < len(dists) else None
        preview = (docs[i] or "")[:300].replace("\n", " ")
        print(f"\nResult {i+1}")
        print(f"Distance: {dist}")
        print(f"Source: {meta.get('source_file')} pages {meta.get('page_start')}-{meta.get('page_end')}")
        print(f"Preview: {preview}...")

    result = IngestPdfResult(
        doc_id=doc_id,
        pdf_path=args.pdf,
        source_file=source_file,
        persist_dir=args.persist_dir,
        collection=args.collection,
        embedding_model=args.embed_model,
        num_pages_total=num_pages_total,
        num_pages_kept=num_pages_kept,
        num_chunks=len(chunks),
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print("\nIngest summary:")
    print(result.model_dump_json(indent=2))

if __name__ == "__main__":
    main()