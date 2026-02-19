from typing import Any, Dict, List, Optional

from app.rag.chroma_client import get_collection, query_collection
from app.rag.embedder import load_embedder

def _to_list(vec) -> list[float]:
    if hasattr(vec, "tolist"):
        return vec.tolist()
    return list(vec)

def retrieve_top_k(
        query: str,
        persist_dir: Optional[str],
        collection_name: str,
        embed_model_name: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
    embedder = load_embedder(embed_model_name)
    q_emb = embedder.encode([query], normalize_embeddings=True)
    q_emb_list = [_to_list(q_emb[0])]

    collection = get_collection(persist_dir, collection_name)
    res = query_collection(collection, q_emb_list, k=top_k)

    docs = res.get("documents", [[]])[0] if isinstance(res, dict) else []
    metas = res.get("metadatas", [[]])[0] if isinstance(res, dict) else []
    dists = res.get("distances", [[]])[0] if isinstance(res, dict) else []

    out: List[Dict[str, Any]] = []
    for i in range(len(docs)):
        meta = metas[i] if i < len(metas) else {}
        dist = float(dists[i]) if i < len(dists) and dists[i] is not None else None

        sim = None
        if dist is not None:
            sim = 1.0 - dist

        out.append(
            {
                "text": docs[i],
                "source_file": meta.get("source_file"),
                "page_start": meta.get("page_start"),
                "page_end": meta.get("page_end"),
                "distance": dist,
                "similarity": sim,
                "doc_id": meta.get("doc_id"),
                "chunk_id": meta.get("chunk_id") or meta.get("id"),
            }
        )
    return out