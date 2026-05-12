"""
agent/router.py — EduAgent v3
LLM-based query classifier using llama-3.1-8b-instant (fast + cheap).

Routes:
  "rag"         — course-specific content → FAISS retrieval
  "wiki"        — encyclopedic/general knowledge → Wikipedia
  "both"        — benefits from course + Wikipedia
  "openlibrary" — book/author search → Open Library API
  "direct"      — conversational / no retrieval needed
"""
import os
import json

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

_ROUTER_MODEL = "llama-3.1-8b-instant"

_SYSTEM_PROMPT = """You are a query router for EduAgent, an educational AI assistant on AI, Machine Learning, and Deep Learning.

Classify the user question into EXACTLY ONE category:
- "rag"         : question about specific course content, lectures, PDFs, or assignments
- "wiki"        : question needing encyclopedic/general knowledge not in course notes
- "both"        : question that benefits from BOTH course material AND Wikipedia
- "openlibrary" : the user explicitly asks for book recommendations, books by an author, or academic reading references
- "direct"      : conversational, greeting, simple calculation, or can be answered without any retrieval

Examples:
  "Résume le chapitre RAG du cours"              → rag
  "Qui a inventé le Transformer ?"               → wiki
  "Explique les embeddings"                       → both
  "Recommande des livres sur le machine learning" → openlibrary
  "Trouve des livres de Ibn Khaldoun"             → openlibrary
  "Books about Python programming"                → openlibrary
  "Merci, c'est clair !"                          → direct

Respond with ONLY valid JSON — no other text:
{"route": "rag", "reason": "brief reason"}"""


def classify_query(query: str) -> dict:
    """
    Classify a user query. Returns {"route": str, "reason": str}.
    Falls back to "both" on any error.
    """
    try:
        llm = ChatGroq(
            model_name=_ROUTER_MODEL,
            temperature=0.0,
        )
        response = llm.invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"Question: {query}"),
        ])
        result = json.loads(response.content.strip())
        route = result.get("route", "both")
        # Validate: only accept known routes
        if route not in ("rag", "wiki", "both", "openlibrary", "direct"):
            route = "both"
        return {"route": route, "reason": result.get("reason", "")}
    except Exception as exc:
        return {"route": "both", "reason": f"Router fallback ({exc})"}
