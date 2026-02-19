from pathlib import Path
from typing import List

def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)

def list_pdfs(pdf_dir: str, recursive: bool = True) -> List[str]:
    base = Path(pdf_dir)
    if not base.exists():
        return []

    if recursive:
        paths = base.rglob("*.pdf")
    else:
        paths = base.glob("*.pdf")

    return [str(p.resolve()) for p in paths if p.is_file()]