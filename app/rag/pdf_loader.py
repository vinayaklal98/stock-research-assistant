from typing import List, Tuple
import fitz

def read_pdf_pages(pdf_path: str) -> List[Tuple[int, str]]:
    """
    Returns a list of (page_number, extracted_text).
    page_number starts at 1.
    """
    doc = fitz.open(pdf_path)
    pages: List[Tuple[int, str]] = []
    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            text = page.get_text("text") or ""
            pages.append((i + 1, text))
    finally:
        doc.close()
    return pages