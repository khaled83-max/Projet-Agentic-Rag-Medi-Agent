"""
ingestion/chunker.py — EduAgent v3
Splits documents into overlapping chunks for FAISS indexing.
Chunk size raised to 800 tokens (from 500) for better semantic coherence
with large AI/ML course PDFs.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size: int = 800, chunk_overlap: int = 100):
    """
    Split documents into chunks.

    Parameters
    ----------
    documents    : list of LangChain Document objects
    chunk_size   : target size of each chunk in characters (default 800)
    chunk_overlap: overlap between consecutive chunks (default 100)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)