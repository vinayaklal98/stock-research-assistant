import re
from typing import Dict, List, Tuple

def normalize_text(text: str) -> str:
    text = (text or "").replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_lines(text: str) -> List[str]:
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()]

def remove_repeated_boilerplate(
        pages: List[Tuple[int, str]],
        freq_threshold: float = 0.35,
        header_lines: int = 3,
        footer_lines: int = 3,
    ) -> List[Tuple[int, str]]:
    """
    Removes repeated header/footer lines that appear across many pages.
    Only considers top/bottom lines as candidates to avoid removing real content.
    """
    if not pages:
        return pages

    line_counts: Dict[str, int] = {}
    page_count = len(pages)

    for _, text in pages:
        lines = split_lines(text)
        if not lines:
            continue

        candidates = lines[:header_lines] + (lines[-footer_lines:] if len(lines) > footer_lines else [])
        for ln in set(candidates):
            if len(ln) < 4:
                continue
            line_counts[ln] = line_counts.get(ln, 0) + 1

    to_remove = {ln for ln, c in line_counts.items() if (c / page_count) >= freq_threshold}

    cleaned: List[Tuple[int, str]] = []
    for page_no, text in pages:
        lines = split_lines(text)
        kept = [ln for ln in lines if ln not in to_remove]
        cleaned.append((page_no, normalize_text("\n".join(kept))))

    return cleaned

def drop_empty_pages(pages: List[Tuple[int, str]], min_chars: int = 40) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for page_no, text in pages:
        t = normalize_text(text)
        if len(t) >= min_chars:
            out.append((page_no, t))
    return out

def normalize_column_name(name: str) -> str:
    """
    Converts CSV header names into snake_case tokens.
    Example: "Stock Price" -> "stock_price"
    """
    s = (name or "").strip().lower()
    s = re.sub(r"[^\w\s]+", " ", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s