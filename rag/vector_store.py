from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

def build_vectorstore(chunks):
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    idx = getattr(vectorstore, "index", None)
    ntotal = getattr(idx, "ntotal", None) if idx is not None else None
    if ntotal is not None:
        print(f"[DEBUG] Total chunks indexed: {ntotal}")
    if ntotal == 0:
        raise ValueError(
            "FAISS index is empty (0 chunks). PDF loading or chunking likely failed."
        )
    vectorstore.save_local("faiss_index")

def load_vectorstore():
    return FAISS.load_local(
        "faiss_index",
        embedding_model,
        allow_dangerous_deserialization=True
    )