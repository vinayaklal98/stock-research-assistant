import argparse
import json
import os
import time
from pathlib import Path

from app.core.config import settings
from app.rag.pdf_loader import read_pdf_pages
from app.rag.chunking import chunk_pages
from app.rag.embedder import load_embedder, embed_texts
from app.rag.chroma_client import get_collection, upsert_chunks, query_collection, doc_exists, delete_doc
from app.schemas.ingest import IngestFolderResult, IngestFileDetail
from app.utils.file_discovery import list_pdfs, ensure_dir
from app.utils.file_hashing import stable_doc_id_from_file
from app.utils.text_cleaning import remove_repeated_boilerplate, drop_empty_pages

def resolve_default_pdf_dir() -> str:
    local = "data/pdfs"
    if os.path.exists(local):
        return local
    return local

def resolve_default_report_path() -> str:
    return "data/processed/ingest_report.json"

def write_report(path: str, payload: dict) -> None:
    ensure_dir(str(Path(path).parent))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=str, default=resolve_default_pdf_dir(), help="Folder containing PDFs")
    parser.add_argument("--recursive", action="store_true", help="Search recursively for PDFs")
    parser.add_argument("--no-recursive", action="store_true", help="Do not search recursively")

    parser.add_argument("--persist-dir", type=str, default=settings.CHROMA_DIR, help="Chroma persistence dir")
    parser.add_argument("--collection", type=str, default="macro_reports", help="Chroma collection")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-small-en-v1.5", help="Embedding model")

    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--overlap-tokens", type=int, default=160)
    parser.add_argument("--min-page-chars", type=int, default=40)
    parser.add_argument("--boilerplate-threshold", type=float, default=0.35)

    parser.add_argument("--force", action="store_true", help="Reingest even if doc exists (deletes old chunks)")
    parser.add_argument("--max-files", type=int, default=0, help="0 means no limit")
    parser.add_argument("--verify", type=str, default="", help="Optional verification query after ingestion")

    parser.add_argument("--report-path", type=str, default=resolve_default_report_path(), help="Write JSON report here")
    args = parser.parse_args()

    recursive = True
    if args.no_recursive:
        recursive = False
    if args.recursive:
        recursive = True

    pdf_paths = list_pdfs(args.pdf_dir, recursive=recursive)
    if not pdf_paths:
        raise FileNotFoundError(f"No PDFs found in: {args.pdf_dir}")

    if args.max_files and args.max_files > 0:
        pdf_paths = pdf_paths[: args.max_files]

    collection = get_collection(args.persist_dir, args.collection)
    embedder = load_embedder(args.embed_model)

    details: list[IngestFileDetail] = []
    ingested = 0
    skipped = 0
    failed = 0

    for pdf_path in pdf_paths:
        t0 = time.time()
        source_file = os.path.basename(pdf_path)
        doc_id = stable_doc_id_from_file(pdf_path, length=16)

        try:
            already = doc_exists(collection, doc_id)
            if already and not args.force:
                details.append(
                    IngestFileDetail(
                        pdf_path=pdf_path,
                        source_file=source_file,
                        doc_id=doc_id,
                        status="skipped",
                        message="already ingested",
                    )
                )
                skipped += 1
                continue

            if already and args.force:
                delete_doc(collection, doc_id)

            pages = read_pdf_pages(pdf_path)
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
                details.append(
                    IngestFileDetail(
                        pdf_path=pdf_path,
                        source_file=source_file,
                        doc_id=doc_id,
                        status="failed",
                        num_pages_total=num_pages_total,
                        num_pages_kept=num_pages_kept,
                        num_chunks=0,
                        message="no chunks produced",
                    )
                )
                failed += 1
                continue

            embeddings = embed_texts(embedder, [c.text for c in chunks], batch_size=32)
            upsert_chunks(collection, chunks, embeddings)

            dt = time.time() - t0
            details.append(
                IngestFileDetail(
                    pdf_path=pdf_path,
                    source_file=source_file,
                    doc_id=doc_id,
                    status="ingested",
                    num_pages_total=num_pages_total,
                    num_pages_kept=num_pages_kept,
                    num_chunks=len(chunks),
                    message=f"ok in {dt:.2f}s",
                )
            )
            ingested += 1

        except Exception as e:
            details.append(
                IngestFileDetail(
                    pdf_path=pdf_path,
                    source_file=source_file,
                    doc_id=doc_id,
                    status="failed",
                    message=str(e),
                )
            )
            failed += 1

    result = IngestFolderResult(
        pdf_dir=args.pdf_dir,
        persist_dir=args.persist_dir,
        collection=args.collection,
        embedding_model=args.embed_model,
        total_pdfs_found=len(pdf_paths),
        ingested=ingested,
        skipped=skipped,
        failed=failed,
        details=details,
        report_path=args.report_path,
    )

    write_report(args.report_path, result.model_dump())
    print(result.model_dump_json(indent=2))

    if args.verify.strip():
        q_emb = embedder.encode([args.verify], normalize_embeddings=True).tolist()
        res = query_collection(collection, q_emb, k=5)

        print("\nVerification top matches:")
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for i in range(min(5, len(docs))):
            meta = metas[i] if i < len(metas) else {}
            dist = dists[i] if i < len(dists) else None
            preview = (docs[i] or "")[:260].replace("\n", " ")
            print(f"\nResult {i + 1}")
            print(f"Distance: {dist}")
            print(f"Source: {meta.get('source_file')} pages {meta.get('page_start')}-{meta.get('page_end')}")
            print(f"Preview: {preview}...")

if __name__ == "__main__":
    main()