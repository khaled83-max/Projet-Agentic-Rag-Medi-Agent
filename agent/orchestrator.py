"""
agent/orchestrator.py — EduAgent v2
─────────────────────────────────────────────────────────────────────────────
Changements vs version originale :
  1. ConversationBufferMemory : l'agent se souvient des échanges précédents.
  2. Paramètres dynamiques k et temperature transmis depuis app.py.
  3. MMR re-ranking : search_type="mmr" avec fetch_k = k*3 pour plus de diversité.
  4. CustomCallbackHandler : intercepte on_tool_start pour enregistrer l'outil
     réellement appelé dans st.session_state["last_tool_used"].
  5. Streaming activé : ChatGroq(streaming=True) + StreamingCallbackHandler
     qui pousse les tokens dans une queue thread-safe pour st.write_stream().
  6. L'agent est reconstruit à chaque changement de k ou temperature.
─────────────────────────────────────────────────────────────────────────────
"""

import queue
import threading
from typing import Any

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_community.memory import ConversationBufferMemory   # déplacé dans langchain_community (LangChain ≥ 0.2)
from langchain.chains import ConversationalRetrievalChain
from rag.vector_store import load_vectorstore


# ─────────────────────────────────────────────
# 1.  Callback : détection fiable de l'outil
# ─────────────────────────────────────────────
class SourceTrackingCallback(BaseCallbackHandler):
    """
    Intercepte on_tool_start pour mémoriser quel outil a été appelé.
    Écrit dans st.session_state["last_tool_used"] :
        "rag"  → retriever local
        "wiki" → Wikipedia
        "both" → les deux (si plusieurs outils dans le même tour)
    """

    def on_retriever_start(self, serialized: dict, query: str, **kwargs: Any) -> None:
        """Appelé quand le retriever FAISS démarre."""
        current = st.session_state.get("last_tool_used", None)
        if current == "wiki":
            st.session_state["last_tool_used"] = "both"
        else:
            st.session_state["last_tool_used"] = "rag"

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        """Appelé quand un outil LangChain (ex. Wikipedia) démarre."""
        tool_name = serialized.get("name", "").lower()
        if "wiki" in tool_name:
            current = st.session_state.get("last_tool_used", None)
            if current == "rag":
                st.session_state["last_tool_used"] = "both"
            else:
                st.session_state["last_tool_used"] = "wiki"


# ─────────────────────────────────────────────
# 2.  Callback : streaming token par token
# ─────────────────────────────────────────────
class StreamingQueueCallback(BaseCallbackHandler):
    """
    Pousse chaque token dans une queue thread-safe.
    app.py lit cette queue via un générateur pour st.write_stream().
    Le sentinel None signale la fin du stream.
    """

    def __init__(self, token_queue: queue.Queue):
        self.q = token_queue

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.q.put(token)

    def on_llm_end(self, *args: Any, **kwargs: Any) -> None:
        self.q.put(None)  # sentinel : fin du flux

    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        self.q.put(None)  # libère le générateur même en cas d'erreur


# ─────────────────────────────────────────────
# 3.  Construction de l'agent / chaîne RAG
# ─────────────────────────────────────────────
def build_agent(k: int = 4, temperature: float = 0.0):
    """
    Construit et retourne :
      - chain  : ConversationalRetrievalChain (avec mémoire)
      - memory : ConversationBufferMemory  (à stocker dans session_state)
      - token_q: queue.Queue pour le streaming

    Paramètres
    ----------
    k           : nombre de chunks récupérés (MMR)
    temperature : température du LLM Groq
    """

    # 3a. Vectorstore + retriever MMR
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",                    # Maximal Marginal Relevance
        search_kwargs={"k": k, "fetch_k": max(k * 3, 8)},
    )

    # 3b. File d'attente pour le streaming token-par-token
    token_q: queue.Queue = queue.Queue()

    # 3c. Callbacks actifs sur cette instance
    callbacks = [
        SourceTrackingCallback(),
        StreamingQueueCallback(token_q),
    ]

    # 3d. LLM Groq avec streaming
    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=temperature,
        streaming=True,
        callbacks=callbacks,
    )

    # 3e. Mémoire conversationnelle (buffer simple)
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    # 3f. Chaîne RAG conversationnelle
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=False,
        verbose=False,
    )

    return chain, memory, token_q