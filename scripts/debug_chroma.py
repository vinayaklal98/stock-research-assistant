from app.core.config import settings
from app.rag.chroma_client import get_collection

def main():
    col = get_collection(settings.CHROMA_DIR, "macro_reports")
    data = col.get(limit=1)
    print("CHROMA_DIR:", settings.CHROMA_DIR)
    print("Has any ids:", len(data.get("ids", [])) > 0)
    if data.get("metadatas"):
        print("Example metadata:", data["metadatas"][0])

if __name__ == "__main__":
    main()