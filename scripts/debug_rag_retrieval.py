"""
Bypass the agent: load FAISS and print top retrieved chunks.

Usage (from project root):
    python scripts/debug_rag_retrieval.py
    python scripts/debug_rag_retrieval.py "Analgesics opioid definition"

Requires faiss_index/ built from data/*.pdf and same embeddings as ingestion.
"""
import os
import sys

from dotenv import load_dotenv

# Project root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

load_dotenv()

from rag.vector_store import load_vectorstore  # noqa: E402
from rag.query_for_retrieval import translate_query_for_retrieval  # noqa: E402


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)

    q = (
        " ".join(sys.argv[1:]).strip()
        if len(sys.argv) > 1
        else "Analgesics opioid definition"
    )
    if not os.path.isdir("faiss_index"):
        print("No faiss_index/ directory. Build the index first (Streamlit or _ensure_index).")
        sys.exit(1)

    vs = load_vectorstore()
    idx = getattr(vs, "index", None)
    ntotal = getattr(idx, "ntotal", None) if idx is not None else None
    print(f"[DEBUG] Total vectors in index: {ntotal}")

    en = translate_query_for_retrieval(q)
    print(f"[DEBUG] Retrieval query (EN): {en!r}")

    retriever = vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5},
    )
    docs = retriever.invoke(en)
    if not docs:
        print("[DEBUG] No docs with EN query; retrying original query…")
        docs = retriever.invoke(q)

    print(f"[DEBUG] Retrieved {len(docs)} document(s)\n")
    for i, doc in enumerate(docs):
        preview = (doc.page_content or "")[:300].replace("\n", " ")
        print(f"--- doc {i + 1} ---\n{preview}\n")


if __name__ == "__main__":
    main()
