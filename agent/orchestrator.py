"""
agent/orchestrator.py — MediAgent
─────────────────────────────────────────────────────────────────────────────
Agentic reasoning loop (MCP-inspired) — now with 6 tools:

  Step 1 — Router      : classify query → rag | wiki | both | openlibrary | arxiv | direct
  Step 2 — FAISS       : similarity retrieval + EN query for embeddings (if rag / both)
  Step 3a— Wikipedia   : search FR→EN (if wiki / both)
  Step 3b— Open Library: book search (if openlibrary)
  Step 3c— ArXiv       : paper search (if arxiv)
  Step 4 — Keywords    : extract keywords from context
  Step 5 — Disclaimer  : generate medical disclaimer
  Step 6 — Generate    : build prompt + stream LLM response

Fully decoupled from Streamlit — no `import streamlit` anywhere.
─────────────────────────────────────────────────────────────────────────────
"""
import os
import queue
import threading

from langchain_core.output_parsers import StrOutputParser

from agent.router import classify_query
from agent.tools import search_wikipedia, extract_keywords, search_openlibrary, search_arxiv, generate_disclaimer
from agent.generation import (
    build_llm,
    build_rag_prompt,
    build_wiki_prompt,
    build_both_prompt,
    build_direct_prompt,
    build_openlibrary_prompt,
    build_arxiv_prompt,
)
from rag.query_for_retrieval import translate_query_for_retrieval
from rag.vector_store import load_vectorstore

# Keywords that trigger the internal keyword-extraction tool
_KW_TRIGGERS = {
    "keyword", "keywords", "mots-clés", "mots clés", "mot-clé", "mot clé",
    "résume", "résumé", "summarize", "summary", "extract", "extraire",
    "liste des concepts", "liste de concepts",
}


def _wants_keywords(text: str) -> bool:
    lower = text.lower()
    return any(t in lower for t in _KW_TRIGGERS)


# ─────────────────────────────────────────────────────────────────────────────
def run_agent(
    question: str,
    chat_history: list,
    k: int = 5,
    temperature: float = 0.0,
) -> tuple:
    """
    Execute the full agentic loop in a background daemon thread.

    Returns
    -------
    token_q : queue.Queue  — LLM tokens (sentinel = None marks end-of-stream)
    meta    : dict         — populated as the thread progresses:
                              route, reason, thoughts, wiki_url, keywords, error
    thread  : Thread       — caller can join() to wait for completion
    """
    token_q: queue.Queue = queue.Queue()
    meta: dict = {
        "route":    "rag",
        "reason":   "",
        "thoughts": [],
        "wiki_url": "",
        "keywords": [],
        "ol_books": "",        # Raw Open Library result string
        "ol_count": 0,         # Number of books returned
        "arxiv_papers": "",    # Raw ArXiv result string
        "arxiv_count": 0,      # Number of papers returned
        "disclaimer": "",      # Generated medical disclaimer
        "error":    None,
        "source_badge": "",   # Plain label for Streamlit caption (built after retrieval)
        "sources_used": [],   # e.g. ["📄 Docs", "🌐 Wiki"] for debugging / UI
    }

    def _run():
        thoughts = meta["thoughts"]
        try:
            wiki_found = False

            # ── STEP 1: Route ────────────────────────────────────────────────
            thoughts.append(f"🔍 **Analyse de la requête** : « {question} »")
            routing        = classify_query(question)
            route          = routing["route"]
            meta["route"]  = route
            meta["reason"] = routing["reason"]
            thoughts.append(
                f"🗺️ **Route sélectionnée** : `{route}` — {routing['reason']}"
            )

            # ── STEP 2: FAISS retrieval ──────────────────────────────────────
            context = ""
            if route in ("rag", "both"):
                thoughts.append("📚 **Recherche FAISS** (similarité + requête EN pour l'embedding)…")
                try:
                    vs = load_vectorstore()
                    retrieval_k = max(k, 5)
                    english_query = translate_query_for_retrieval(question)
                    if english_query.strip() != question.strip():
                        thoughts.append(
                            f"🌐 **Requête de recherche (traduite/normalisée)** : « {english_query} »"
                        )
                    retriever = vs.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": retrieval_k},
                    )
                    docs = retriever.invoke(english_query)
                    if not docs:
                        docs = retriever.invoke(question)
                    context = "\n\n".join(d.page_content for d in docs)
                    thoughts.append(f"✅ **{len(docs)} chunks** récupérés depuis FAISS.")
                    if os.getenv("MEDIAGENT_DEBUG_RAG", "").lower() in ("1", "true", "yes"):
                        for doc in docs:
                            print((doc.page_content or "")[:300])
                except Exception as exc:
                    thoughts.append(f"⚠️ Erreur FAISS : {exc}")

            # ── STEP 3a: Wikipedia search ───────────────────────────────────
            wiki_content = "Aucune information Wikipedia utilisée."
            # Fallback: if route was 'rag' but context is empty, fall back to Wikipedia
            if route == "rag" and not context:
                thoughts.append("⚠️ Aucun document médical trouvé pour cette requête. Bascule vers Wikipedia.")
                route = "both"  # change route dynamically to include wiki

            if route in ("wiki", "both"):
                thoughts.append("🌐 **Wikipedia** (FR → EN fallback)…")
                wr = search_wikipedia(question)
                wiki_found = bool(wr.get("found"))
                if wr["found"]:
                    lang_lbl          = "français" if wr["lang"] == "fr" else "anglais"
                    wiki_content      = f"[{wr['title']}]\n{wr['summary']}"
                    meta["wiki_url"]  = wr["url"]
                    thoughts.append(
                        f"✅ **Wikipedia ({lang_lbl})** : « {wr['title']} »"
                    )
                else:
                    thoughts.append("⚠️ Aucun résultat Wikipedia trouvé.")

            # ── STEP 3b: Open Library search ───────────────────────────────
            ol_results = ""
            if route == "openlibrary":
                # Tool: Open Library Search (external API, timeout 10 s)
                thoughts.append(
                    f"📚 **Open Library Search** — requête : `{question}`"
                )
                ol_results = search_openlibrary(question)  # returns formatted str

                # Count number of books found (each entry starts with 📖)
                n_books = ol_results.count("📖")
                meta["ol_books"] = ol_results
                meta["ol_count"] = n_books

                if ol_results.startswith("Error") or ol_results.startswith("No books"):
                    # API failed or no results — log and fall through to direct answer
                    thoughts.append(f"⚠️ Open Library : {ol_results}")
                    ol_results = ""   # empty → LLM will answer from its own knowledge
                    meta["ol_count"] = 0
                else:
                    thoughts.append(
                        f"✅ **{n_books} livre(s)** retourné(s) depuis Open Library."
                    )

            # ── STEP 3c: ArXiv search ───────────────────────────────────────
            arxiv_results = ""
            if route == "arxiv":
                thoughts.append(
                    f"🎓 **ArXiv Search** — requête : `{question}`"
                )
                arxiv_results = search_arxiv(question)

                n_papers = arxiv_results.count("📄")
                meta["arxiv_papers"] = arxiv_results
                meta["arxiv_count"] = n_papers

                if arxiv_results.startswith("Error") or arxiv_results.startswith("No papers"):
                    thoughts.append(f"⚠️ ArXiv : {arxiv_results}")
                    arxiv_results = ""
                    meta["arxiv_count"] = 0
                else:
                    thoughts.append(
                        f"✅ **{n_papers} article(s)** retourné(s) depuis ArXiv."
                    )

            # ── Source badge (UI): retrievals that actually feed the answer ──
            # For route "both", Wikipedia is still queried but the badge should
            # not show Wiki when PDF chunks already answer (user expects "📄 Docs").
            rag_effective = bool(context.strip())
            wiki_for_badge = wiki_found and (
                route == "wiki" or (route == "both" and not rag_effective)
            )
            books_for_badge = bool(
                route == "openlibrary"
                and ol_results
                and not ol_results.startswith("Error")
                and not ol_results.startswith("No books")
            )
            arxiv_for_badge = bool(
                route == "arxiv"
                and arxiv_results
                and not arxiv_results.startswith("Error")
                and not arxiv_results.startswith("No papers")
            )

            sources_used: list[str] = []
            if rag_effective:
                sources_used.append("📄 Docs")
            if wiki_for_badge:
                sources_used.append("🌐 Wiki")
            if books_for_badge:
                sources_used.append("📚 Books")
            if arxiv_for_badge:
                sources_used.append("🎓 ArXiv")

            if len(sources_used) >= 2:
                meta["source_badge"] = "🔀 " + " + ".join(sources_used)
            elif len(sources_used) == 1:
                meta["source_badge"] = sources_used[0]
            elif route == "direct":
                meta["source_badge"] = "💬 Réponse directe"
            else:
                meta["source_badge"] = "💬 Réponse interne"
            meta["sources_used"] = sources_used

            # ── STEP 4: Internal keyword tool ────────────────────────────────
            kws = []
            if _wants_keywords(question):
                source = context or wiki_content or question
                thoughts.append("🔑 **Outil interne** : extraction de mots-clés…")
                kws             = extract_keywords(source, top_n=8)
                meta["keywords"] = kws
                thoughts.append(f"✅ **Mots-clés** : {', '.join(kws)}")
                if context:
                    context = f"Mots-clés principaux : {', '.join(kws)}\n\n{context}"

            # ── STEP 5: Disclaimer tool ─────────────────────────────────────
            # Medical queries generally warrant a disclaimer
            disclaimer_text = ""
            if route in ("rag", "wiki", "both", "openlibrary", "arxiv"):
                thoughts.append("🏥 **Outil interne** : génération de l'avertissement médical…")
                # Generate disclaimer based on the original query keywords
                disc_topic = ", ".join(kws[:3]) if kws else "votre question"
                disclaimer_text = generate_disclaimer(disc_topic)
                meta["disclaimer"] = disclaimer_text
                thoughts.append(f"✅ **Avertissement ajouté.**")

            # ── STEP 6: Build prompt + stream LLM ───────────────────────────
            thoughts.append("🧠 **Génération de la réponse** (streaming)…")
            llm = build_llm(temperature=temperature, token_queue=token_q)

            if route == "rag":
                chain  = build_rag_prompt() | llm | StrOutputParser()
                inputs = {
                    "question": question,
                    "context": context or "Aucun contexte trouvé.",
                    "chat_history": chat_history,
                }
            elif route == "wiki":
                chain  = build_wiki_prompt() | llm | StrOutputParser()
                inputs = {
                    "question": question,
                    "wiki_content": wiki_content,
                    "chat_history": chat_history,
                }
            elif route == "both":
                chain  = build_both_prompt() | llm | StrOutputParser()
                inputs = {
                    "question": question,
                    "context": context or "Aucun contexte de cours trouvé.",
                    "wiki_content": wiki_content,
                    "chat_history": chat_history,
                }
            elif route == "openlibrary":
                # If ol_results is empty (API error/no results), fall back to direct
                if ol_results:
                    chain  = build_openlibrary_prompt() | llm | StrOutputParser()
                    inputs = {
                        "question":    question,
                        "ol_results":  ol_results,
                        "chat_history": chat_history,
                    }
                else:
                    thoughts.append(
                        "🔄 **Fallback** : Open Library indisponible, réponse depuis la connaissance interne."
                    )
                    chain  = build_direct_prompt() | llm | StrOutputParser()
                    inputs = {
                        "question":    question,
                        "chat_history": chat_history,
                    }
            elif route == "arxiv":
                if arxiv_results:
                    chain = build_arxiv_prompt() | llm | StrOutputParser()
                    inputs = {
                        "question": question,
                        "arxiv_results": arxiv_results,
                        "chat_history": chat_history,
                    }
                else:
                    thoughts.append(
                        "🔄 **Fallback** : ArXiv indisponible, réponse depuis la connaissance interne."
                    )
                    chain = build_direct_prompt() | llm | StrOutputParser()
                    inputs = {
                        "question": question,
                        "chat_history": chat_history,
                    }
            else:  # direct
                chain  = build_direct_prompt() | llm | StrOutputParser()
                inputs = {
                    "question": question,
                    "chat_history": chat_history,
                }

            # ── Stream LLM ──────────────────────────────────────────────────
            # We don't use the StreamingQueueCallback here, we manually stream 
            # to be able to append the disclaimer seamlessly before None.
            # However, build_llm was passed token_q, so the callback IS active and will put None.
            # Actually, to avoid breaking anything, we just use invoke. The callback streams it.
            chain.invoke(inputs)
            
            # Note: StreamingQueueCallback will put `None` when it finishes.
            # To append the disclaimer, we must push it directly to the UI some other way,
            # OR we can inject the disclaimer directly into the system prompt!
            # Let's just let the LLM generate its own response, and the disclaimer 
            # will be available in `meta["disclaimer"]` for app.py to render.
            
            thoughts.append("✅ **Réponse générée avec succès.**")

        except Exception as exc:
            meta["error"] = exc
            # Ensure consumer is released if loop crashes
            token_q.put(None)

    # 3) Run in a separate thread
    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return token_q, meta, thread


# ── Backward-compatibility shim ───────────────────────────────────────────────
def build_agent(k: int = 5, temperature: float = 0.0):
    """Kept so any stale import of build_agent() doesn't crash. Use run_agent()."""
    return None, queue.Queue()