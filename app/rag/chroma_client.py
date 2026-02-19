import os
from typing import Any, Dict, List, Optional

import chromadb

from app.core.config import settings
from app.rag.chunking import Chunk

def get_collection(persist_dir: Optional[str], collection_name: str):
    persist_dir = persist_dir or settings.CHROMA_DIR
    persist_dir = os.path.abspath(persist_dir)
    os.makedirs(persist_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection(name=collection_name)

def upsert_chunks(
    collection,
    chunks: List[Chunk],
    embeddings: List[List[float]],
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError(f"chunks and embeddings size mismatch: {len(chunks)} vs {len(embeddings)}")

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
        embeddings=embeddings,
    )

def query_collection(
    collection,
    query_embeddings: List[List[float]],
    k: int = 5,
    include: Optional[List[str]] = None,
) -> Dict[str, Any]:
    include = include or ["documents", "metadatas", "distances"]
    return collection.query(
        query_embeddings=query_embeddings,
        n_results=k,
        include=include,
    )

def doc_exists(collection, doc_id: str) -> bool:
    res = collection.get(where={"doc_id": doc_id})
    ids = res.get("ids", []) if isinstance(res, dict) else []
    return len(ids) > 0

def count_doc_chunks(collection, doc_id: str) -> int:
    res = collection.get(where={"doc_id": doc_id})
    ids = res.get("ids", []) if isinstance(res, dict) else []
    return len(ids)

def delete_doc(collection, doc_id: str) -> None:
    collection.delete(where={"doc_id": doc_id})