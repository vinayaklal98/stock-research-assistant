import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

from app.utils.text_cleaning import normalize_text

@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]

def get_token_len_fn() -> Callable[[str], int]:
    """
    Uses tiktoken when available. Otherwise falls back to a rough estimate.
    """
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")

        def token_len(x: str) -> int:
            return len(enc.encode(x))

        return token_len
    except Exception:
        def token_len(x: str) -> int:
            words = len((x or "").split())
            return int(words / 0.75) if words else 0

        return token_len

def chunk_pages(
        pages: List[Tuple[int, str]],
        doc_id: str,
        source_file: str,
        max_tokens: int = 900,
        overlap_tokens: int = 160,
    ) -> List[Chunk]:
    token_len = get_token_len_fn()

    chunks: List[Chunk] = []
    buffer_parts: List[str] = []
    buffer_pages: List[int] = []
    chunk_index = 0
    current_tokens = 0

    def overlap_text(full_text: str) -> str:
        if overlap_tokens <= 0:
            return ""
        words = full_text.split()
        if not words:
            return ""
        overlap_words = int(overlap_tokens * 0.75)
        if overlap_words <= 0:
            return ""
        return " ".join(words[-overlap_words:]) if overlap_words < len(words) else full_text

    def flush():
        nonlocal chunk_index, current_tokens
        if not buffer_parts:
            return

        text = normalize_text("\n\n".join(buffer_parts))
        if not text:
            buffer_parts.clear()
            buffer_pages.clear()
            current_tokens = 0
            return

        page_start = min(buffer_pages)
        page_end = max(buffer_pages)

        chunk_id = f"{doc_id}_p{page_start}-{page_end}_c{chunk_index}"
        metadata = {
            "doc_id": doc_id,
            "source_file": source_file,
            "page_start": page_start,
            "page_end": page_end,
            "chunk_index": chunk_index,
        }
        chunks.append(Chunk(chunk_id=chunk_id, text=text, metadata=metadata))
        chunk_index += 1

        buffer_parts.clear()
        buffer_pages.clear()
        current_tokens = 0

    for page_no, page_text in pages:
        page_text = normalize_text(page_text)
        if not page_text:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
        for para in paragraphs:
            para_tokens = token_len(para)

            if buffer_parts and (current_tokens + para_tokens) > max_tokens:
                full_text = "\n\n".join(buffer_parts)
                ov = overlap_text(full_text)

                flush()

                if ov:
                    buffer_parts.append(ov)
                    buffer_pages.append(page_no)
                    current_tokens += token_len(ov)

            buffer_parts.append(para)
            buffer_pages.append(page_no)
            current_tokens += para_tokens

    if buffer_parts:
        flush()

    return chunks