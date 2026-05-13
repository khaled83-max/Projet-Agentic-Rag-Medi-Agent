"""
Translate (or normalize) the user question for embedding-based retrieval.

French questions against English textbooks align poorly in embedding space;
we ask Groq for a short English search query, then fall back to the original
text on any failure.
"""
import os

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

_TRANSLATOR_MODEL = "llama-3.1-8b-instant"


def translate_query_for_retrieval(query: str) -> str:
    """Return an English-focused search string for FAISS; unchanged if API fails."""
    if not query or not query.strip():
        return query
    if not os.getenv("GROQ_API_KEY"):
        return query
    try:
        llm = ChatGroq(model_name=_TRANSLATOR_MODEL, temperature=0.0)
        response = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Translate the user's message into a concise English search query "
                        "for finding passages in English medical textbooks. "
                        "Preserve drug names, anatomy terms, and technical vocabulary. "
                        "Output only the search query, one line, no quotes or explanation. "
                        "If the input is already English, return it unchanged or slightly tightened."
                    )
                ),
                HumanMessage(content=query),
            ]
        )
        text = (response.content or "").strip()
        return text if text else query
    except Exception:
        return query
