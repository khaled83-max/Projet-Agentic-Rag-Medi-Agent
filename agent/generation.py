"""
agent/generation.py — MediAgent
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
_SYS_BASE = """Tu es MediAgent, un assistant médical IA professionnel.
Tu réponds aux questions médicales en te basant sur le contexte fourni
(documents médicaux, Wikipedia, etc.).

Règles :
- Ne jamais inventer des faits médicaux qui ne figurent pas dans le contexte
- Si le contexte contient des informations pertinentes, même partielles ou implicites,
  synthétise-les et réponds dans la langue de l'utilisateur
- Ne dis pas que l'information est absente si le contexte permet raisonnablement
  de répondre (y compris par des extraits partiels)
- Utilise cette phrase uniquement si le contexte pertinent est vide ou totalement
  sans lien avec la question :
  "Je n'ai pas pu trouver d'informations fiables à ce sujet dans les documents médicaux."
- Ne jamais fournir de diagnostic — recommande toujours de consulter un médecin
- Sois concis, clair et professionnel"""


def build_rag_prompt() -> ChatPromptTemplate:
    """RAG-only: answer from retrieved medical chunks."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Utilise le contexte médical suivant pour répondre à la question.\n\n"
            "Contexte :\n{context}\n\n"
            "Réponds en t'appuyant sur ce contexte. Si une partie seulement répond à la question, "
            "exploite-la et précise ce qui manque éventuellement.",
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
            "Utilise les informations Wikipedia suivantes pour répondre.\n"
            "Cite la source Wikipedia lorsque cela est pertinent.\n\n"
            "=== SOURCE WIKIPEDIA ===\n{wiki_content}\n"
            "========================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_both_prompt() -> ChatPromptTemplate:
    """Combined: medical docs + Wikipedia."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Règle de priorité stricte :\n"
            "1. LIS D'ABORD les DOCUMENTS MÉDICAUX. Si le contexte contient des éléments pertinents "
            "(même partiels), base-toi dessus en priorité et cite les documents médicaux.\n"
            "2. N'utilise Wikipedia que si les documents médicaux sont vides ou sans aucun lien "
            "avec la question.\n"
            "3. Précise toujours la source principale (ex: 'Selon les documents médicaux...' ou "
            "'D'après Wikipedia...').\n\n"
            "=== DOCUMENTS MÉDICAUX ===\n{context}\n"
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
        ("system", _SYS_BASE + "\nRéponds directement et de manière concise, en gardant à l'esprit que tu es un assistant médical."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


def build_openlibrary_prompt() -> ChatPromptTemplate:
    """Open Library: present book results conversationally and add value."""
    return ChatPromptTemplate.from_messages([
        (
            "system",
            _SYS_BASE + "\n\n"
            "Voici les résultats de recherche d'Open Library (openlibrary.org) "
            "correspondant à la demande de l'utilisateur pour des manuels médicaux.\n"
            "Présente ces livres de manière engageante, explique brièvement leur pertinence, "
            "et ajoute une recommandation personnalisée basée sur le contexte.\n\n"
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
            "Voici des résultats de recherche d'articles scientifiques d'arXiv "
            "correspondant à la demande de recherche médicale de l'utilisateur.\n"
            "Présente ces articles de manière structurée et claire. "
            "Résume brièvement la contribution de chaque article pour aider l'utilisateur "
            "à comprendre s'il est pertinent pour sa recherche.\n\n"
            "=== RÉSULTATS ARXIV ===\n{arxiv_results}\n"
            "=======================",
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])

