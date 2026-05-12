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
- "rag"         : question sur des documents médicaux téléchargés, guides cliniques ou dossiers patients
- "wiki"        : connaissances médicales générales, définitions de maladies, anatomie ou pharmacologie
- "both"        : question qui bénéficie À LA FOIS des documents médicaux téléchargés ET de Wikipedia
- "openlibrary" : l'utilisateur demande explicitement des manuels médicaux ou des références cliniques
- "arxiv"       : l'utilisateur demande explicitement des articles scientifiques médicaux ou des recherches récentes
- "direct"      : conversationnel, salutations, calcul simple ou requêtes hors sujet (non médicales)

Exemples :
  "Quels sont les symptômes du diabète de type 2 ?"           → wiki
  "Résume le PDF médical téléchargé"                          → rag
  "Explique comment fonctionne l'ibuprofène"                  → wiki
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
