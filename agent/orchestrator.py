"""
agent/orchestrator.py — EduAgent v3
─────────────────────────────────────────────────────────────────────────────
Compatible LangChain 0.3+ : suppression de ConversationBufferMemory et
ConversationalRetrievalChain (toutes deux retirées dans 0.3).

Remplacé par :
  - Gestion de l'historique via HumanMessage / AIMessage (langchain_core)
  - LCEL chaîne moderne : retriever | prompt | llm | parser
  - L'historique est passé directement dans le prompt (MessagesPlaceholder)
  - app.py construit la liste de messages à partir de st.session_state

Fonctionnalités conservées :
  1. Paramètres dynamiques k et temperature
  2. MMR re-ranking (search_type="mmr")
  3. SourceTrackingCallback — détection fiable de l'outil appelé
  4. StreamingQueueCallback — streaming token par token via queue.Queue
─────────────────────────────────────────────────────────────────────────────
"""

import queue
from typing import Any

import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from rag.vector_store import load_vectorstore


# ─────────────────────────────────────────────
# 1.  Callback : détection fiable de l'outil
# ─────────────────────────────────────────────
class SourceTrackingCallback(BaseCallbackHandler):
    """
    Intercepte on_retriever_start et on_tool_start pour enregistrer
    quel outil a réellement été appelé dans st.session_state["last_tool_used"].
    Valeurs possibles : "rag" | "wiki" | "both"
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
# 3.  Construction de la chaîne RAG (LCEL)
# ─────────────────────────────────────────────
def build_agent(k: int = 4, temperature: float = 0.0):
    """
    Construit et retourne :
      - chain   : chaîne LCEL avec retriever MMR + mémoire conversationnelle
      - token_q : queue.Queue pour le streaming token par token

    La chaîne attend un dict avec :
        { "question": str, "chat_history": list[BaseMessage] }

    Paramètres
    ----------
    k           : nombre de chunks récupérés (MMR)
    temperature : température du LLM Groq
    """

    # 3a. Vectorstore + retriever MMR
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": max(k * 3, 8)},
    )

    # 3b. File d'attente pour le streaming
    token_q: queue.Queue = queue.Queue()

    # 3c. Callbacks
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

    # 3e. Prompt avec historique conversationnel
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Tu es EduAgent, un assistant pédagogique expert en IA, "
            "Machine Learning et Deep Learning. "
            "Utilise le contexte suivant pour répondre à la question. "
            "Si tu ne sais pas, dis-le simplement.\n\n"
            "Contexte :\n{context}",
        ),
        MessagesPlaceholder(variable_name="chat_history"),  # mémoire conversationnelle
        ("human", "{question}"),
    ])

    # 3f. Fonction pour formater les documents récupérés
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # 3g. Chaîne LCEL complète
    chain = (
        RunnablePassthrough.assign(
            context=RunnableLambda(lambda x: format_docs(retriever.invoke(x["question"])))
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, token_q