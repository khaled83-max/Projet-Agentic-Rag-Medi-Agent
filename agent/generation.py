"""
agent/generation.py — EduAgent v3
LLM factory + prompt templates for every route
(rag / wiki / both / openlibrary / arxiv / direct).
"""
import queue
from typing import Any

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.callbacks.base import BaseCallbackHandler

_GENERATION_MODEL = "llama-3.3-70b-versatile"


# ── Streaming callback ────────────────────────────────────────────────────────
class StreamingQueueCallback(BaseCallbackHandler):
    """
    Pushes each generated token into a thread-safe queue.
    app.py reads via a generator for st.write_stream().
    None is the sentinel that signals end-of-stream.
    """

    def __init__(self, token_queue: queue.Queue):
        self.q = token_queue

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.q.put(token)

    def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
        self.q.put(None)        # end-of-stream sentinel

    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        self.q.put(None)        # release consumer even on error


# ── LLM factory ──────────────────────────────────────────────────────────────
def build_llm(temperature: float = 0.0, token_queue: queue.Queue | None = None):
    """Build the Groq generation LLM, optionally with streaming callback."""
    callbacks = [StreamingQueueCallback(token_queue)] if token_queue else []
    return ChatGroq(
        model_name=_GENERATION_MODEL,
        temperature=temperature,
        streaming=True,
        callbacks=callbacks,
    )


# ── Prompt templates ─────────────────────────────────────────────────────────
_SYS_BASE = (
    "Tu es EduAgent, un assistant pédagogique expert en IA, "
    "Machine Learning et Deep Learning. "
    "Réponds de manière structurée et pédagogique, avec des exemples si possible."
)


def build_rag_prompt() -> ChatPromptTemplate:
    """RAG-only: answer from retrieved course chunks."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Utilise UNIQUEMENT le contexte extrait des cours ci-dessous.\n"
            "Si le contexte ne contient pas la réponse, dis-le clairement.\n\n"
            "=== CONTEXTE DES COURS ===\n{context}\n"
            "=========================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_wiki_prompt() -> ChatPromptTemplate:
    """Wiki-only: answer from Wikipedia snippet."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Utilise les informations Wikipedia ci-dessous pour répondre.\n"
            "Cite la source Wikipedia quand pertinent.\n\n"
            "=== SOURCE WIKIPEDIA ===\n{wiki_content}\n"
            "========================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_both_prompt() -> ChatPromptTemplate:
    """Combined: course docs + Wikipedia."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Combine les deux sources pour une réponse complète.\n"
            "Indique clairement ce qui vient du cours et ce qui vient de Wikipedia.\n\n"
            "=== CONTEXTE DES COURS ===\n{context}\n"
            "=========================\n\n"
            "=== SOURCE WIKIPEDIA ===\n{wiki_content}\n"
            "========================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_direct_prompt() -> ChatPromptTemplate:
    """Direct: no retrieval, pure LLM answer."""
    return ChatPromptTemplate.from_messages([
        ("system", _SYS_BASE + "\nRéponds directement et de manière concise."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_openlibrary_prompt() -> ChatPromptTemplate:
    """Open Library: present book results conversationally and add value."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Voici des résultats de recherche depuis Open Library (openlibrary.org) "
            "correspondant à la requête de l'utilisateur.\n"
            "Présente ces livres de manière engageante, explique brièvement "
            "la pertinence de chaque ouvrage, et ajoute une recommandation "
            "personnalisée basée sur le contexte de la question.\n\n"
            "=== RÉSULTATS OPEN LIBRARY ===\n{ol_results}\n"
            "==============================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_arxiv_prompt() -> ChatPromptTemplate:
    """ArXiv: present academic papers conversationally."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Voici des résultats de recherche d'articles scientifiques depuis arXiv "
            "correspondant à la requête de l'utilisateur.\n"
            "Présente ces articles de manière structurée et claire. "
            "Résume très brièvement l'apport de chaque papier pour aider l'utilisateur "
            "à comprendre s'il est pertinent pour sa recherche.\n\n"
            "=== RÉSULTATS ARXIV ===\n{arxiv_results}\n"
            "=======================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

