"""
ingestion/chunker.py — MediAgent
Splits documents into overlapping chunks for FAISS indexing.
Chunk size set to 500 tokens with 50 overlap for medical texts.
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Split documents into chunks.

    Parameters
    ----------
    documents    : list of LangChain Document objects
    chunk_size   : target size of each chunk in characters (default 500)
    chunk_overlap: overlap between consecutive chunks (default 50)
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)