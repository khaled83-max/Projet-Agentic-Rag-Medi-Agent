"""
agent/router.py — MediAgent
LLM-based query classifier using llama-3.1-8b-instant (fast + cheap).

Routes:
  "rag"         — specific medical documents/uploaded PDFs → FAISS retrieval
  "wiki"        — general medical/disease/anatomy → Wikipedia
  "both"        — benefits from uploaded medical PDFs + Wikipedia
  "openlibrary" — medical textbooks/references → Open Library API
  "arxiv"       — scientific medical papers/research → ArXiv API
  "direct"      — conversational / greeting / off-topic
"""
import os
import json

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

_ROUTER_MODEL = "llama-3.1-8b-instant"

_SYSTEM_PROMPT = """Tu es un routeur de requêtes pour MediAgent, un assistant médical IA professionnel.

Classifie la question de l'utilisateur dans EXACTEMENT UNE des catégories suivantes :
- "both"        : TOUTES les questions médicales générales, symptômes, traitements, médicaments, anatomie, ou questions sur les documents téléchargés (recherche à la fois dans les PDF ET sur Wikipedia pour garantir une réponse).
- "rag"         : UNIQUEMENT si l'utilisateur demande explicitement de chercher *exclusivement* dans les documents téléchargés.
- "wiki"        : UNIQUEMENT si l'utilisateur demande explicitement de chercher *exclusivement* sur Wikipedia.
- "openlibrary" : l'utilisateur demande explicitement des manuels médicaux ou des références cliniques.
- "arxiv"       : l'utilisateur demande explicitement des articles scientifiques médicaux ou des recherches récentes.
- "direct"      : conversationnel, salutations, calcul simple ou requêtes hors sujet (non médicales).

Exemples :
  "Quels sont les symptômes du diabète de type 2 ?"           → both
  "Résume le PDF médical téléchargé"                          → both
  "Explique comment fonctionne l'ibuprofène"                  → both
  "Que dit uniquement Wikipedia sur l'ibuprofène ?"           → wiki
  "Recommande des manuels sur la neurochirurgie"              → openlibrary
  "Trouve des articles de recherche récents sur l'ARNm"       → arxiv
  "Bonjour, comment ça va ?"                                  → direct

Réponds UNIQUEMENT avec un JSON valide — aucun autre texte :
{"route": "rag", "reason": "brève explication"}"""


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
        if route not in ("rag", "wiki", "both", "openlibrary", "arxiv", "direct"):
            route = "both"
        return {"route": route, "reason": result.get("reason", "")}
    except Exception as exc:
        return {"route": "both", "reason": f"Router fallback ({exc})"}
