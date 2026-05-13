"""
app.py — EduAgent v3
─────────────────────────────────────────────────────────────────────────────
Streamlit UI entry point.

Key changes vs. v2:
  - Uses run_agent() from agent.orchestrator (full 5-step agentic loop)
  - No longer stores a persistent "chain" in session_state
  - Conversational memory built via agent.memory.build_chat_history()
  - "🧠 Agent Thoughts" expandable trace on every AI response
  - Wikipedia source link shown when wiki/both route used
  - Keyword pills displayed when keyword tool was triggered
  - Source tag (📚 / 🌐 / 🔀 / 💬) now reflects actual routing decision
─────────────────────────────────────────────────────────────────────────────
"""

import os
import shutil

import streamlit as st
from dotenv import load_dotenv

from agent.memory import build_chat_history
from agent.orchestrator import run_agent

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediAgent — Assistant Médical IA",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="auto",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #F8FAFC;
    border-right: 1px solid #e8e8e6;
    padding-top: 0;
}
.stChatMessage[data-testid="chat-message-assistant"] {
    border-left: 4px solid #0077B6 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding: 0; }

/* Main */
.main .block-container { padding: 0; max-width: 100%; }

/* Hide default Streamlit chrome */
#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }
header[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
    height: 0px !important;
    min-height: 0px !important;
    overflow: visible !important;
}

/* ── Message bubbles ── */
.user-msg  { display:flex; justify-content:flex-end; margin:12px 0; }
.user-bubble {
    background: #534AB7; color: white;
    padding: 12px 16px; border-radius: 18px 18px 4px 18px;
    max-width: 72%; font-size: 14px; line-height: 1.65;
}
.ai-msg    { display:flex; gap:12px; align-items:flex-start; margin:12px 0; }
.ai-avatar {
    width:32px; height:32px; border-radius:50%;
    background:#EEEDFE; display:flex; align-items:center;
    justify-content:center; font-size:16px; flex-shrink:0;
    margin-top:2px; border:1px solid #e0defc;
}
.ai-bubble {
    background:#f5f5f3; border:1px solid #e8e8e6;
    padding:12px 16px; border-radius:4px 18px 18px 18px;
    max-width:72%; font-size:14px; line-height:1.7; color:#1a1a1a;
}

/* Source tags */
.source-tag {
    display:inline-flex; align-items:center; gap:4px;
    padding:3px 8px; border-radius:20px;
    font-size:11px; font-weight:500; margin-top:8px;
}
.source-rag    { background:#EAF3DE; color:#27500A; }
.source-wiki   { background:#E6F1FB; color:#0C447C; }
.source-both   { background:#F5F0FF; color:#3C3489; }
.source-direct { background:#FFF4E5; color:#7A4100; }
.source-openlibrary { background:#FFF0F7; color:#7A0048; }
.source-arxiv { background:#F0F4FF; color:#004085; }

/* Welcome */
.welcome-container {
    display:flex; flex-direction:column; align-items:center;
    justify-content:center; padding:80px 40px; text-align:center;
}
.welcome-logo  { font-size:48px; margin-bottom:16px; }
.welcome-title { font-size:24px; font-weight:600; color:#1a1a1a; margin-bottom:8px; }
.welcome-sub   {
    font-size:15px; color:#666; max-width:420px;
    line-height:1.6; margin-bottom:32px;
}

/* Keyword pills */
.kw-pill {
    display:inline-block; background:#EEEDFE; color:#534AB7;
    border-radius:12px; padding:2px 10px; font-size:11px;
    font-weight:500; margin:2px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_index():
    """Build FAISS index from PDFs in data/. Raises on empty corpus."""
    from ingestion.loader import load_documents
    from ingestion.chunker import chunk_documents
    from rag.vector_store import build_vectorstore

    if not os.path.exists("data") or not any(
        f.endswith(".pdf") for f in os.listdir("data")
    ):
        raise FileNotFoundError("Aucun PDF trouvé dans data/. Ajoutez vos cours.")

    docs = load_documents("data/")
    if not docs:
        raise ValueError("Les PDFs trouvés sont vides ou illisibles.")

    chunks = chunk_documents(docs)
    build_vectorstore(chunks)


def _classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if "api" in msg and ("key" in msg or "auth" in msg or "401" in msg):
        return "❌ **Clé API invalide.** Vérifiez votre `GROQ_API_KEY` dans `.env`."
    if "timeout" in msg or "connection" in msg or "503" in msg:
        return "🌐 **Problème de connexion.** Vérifiez votre accès Internet."
    if "faiss" in msg or "index" in msg or "deserializ" in msg:
        return "🗂️ **Index FAISS corrompu.** Cliquez sur **🔄 Reconstruire l'index**."
    if "pdf" in msg or "vide" in msg:
        return "📂 **Aucun PDF dans `data/`.** Ajoutez vos cours puis relancez."
    return f"⚠️ Erreur : {exc}"


def _route_tag(route: str) -> str:
    tags = {
        "rag":         '<span class="source-tag source-rag">📄 Docs Médicaux</span>',
        "wiki":        '<span class="source-tag source-wiki">🌐 Wikipedia</span>',
        "both":        '<span class="source-tag source-both">🔀 Docs + Wiki</span>',
        "direct":      '<span class="source-tag source-direct">💬 Réponse Directe</span>',
        "openlibrary": '<span class="source-tag source-openlibrary">📖 Open Library</span>',
        "arxiv":       '<span class="source-tag source-arxiv">🎓 ArXiv</span>',
    }
    return tags.get(route, tags["rag"])


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════════════

if "messages"   not in st.session_state: st.session_state["messages"]   = []
if "agent_k"    not in st.session_state: st.session_state["agent_k"]    = 5
if "agent_temp" not in st.session_state: st.session_state["agent_temp"] = 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style="padding:20px 16px 12px;border-bottom:1px solid #e8e8e6;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
            <div style="width:32px;height:32px;border-radius:50%;background:#0077B6;
                        display:flex;align-items:center;justify-content:center;font-size:15px;">🏥</div>
            <div>
                <div style="font-size:14px;font-weight:600;color:#1a1a1a;">MediAgent</div>
                <div style="font-size:11px;color:#888;">Assistant Médical IA</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='padding:12px 16px 4px;font-size:11px;color:#999;"
                "text-transform:uppercase;letter-spacing:.06em;font-weight:500'>Conversation</div>",
                unsafe_allow_html=True)

    if st.button("✏️  Nouvelle conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>",
                unsafe_allow_html=True)

    # ── Parameters ──
    with st.expander("⚙️ Paramètres"):
        k    = st.slider("Chunks récupérés (top-k)", 1, 8,  st.session_state["agent_k"])
        temp = st.slider("Température LLM",          0.0, 1.0,
                         st.session_state["agent_temp"], 0.1)
        st.caption("Température 0 = réponses précises et déterministes")

    # Persist slider values
    st.session_state["agent_k"]    = k
    st.session_state["agent_temp"] = temp

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>",
                unsafe_allow_html=True)

    # ── System status ──
    groq_ok   = bool(os.getenv("GROQ_API_KEY"))
    corpus_ok = (
        os.path.exists("data") and
        any(f.endswith(".pdf") for f in os.listdir("data"))
    ) if os.path.exists("data") else False
    index_ok  = os.path.exists("faiss_index")

    st.markdown("**Statut du système**")
    st.markdown(f"{'✅' if groq_ok   else '❌'} Clé API Groq")
    st.markdown(f"{'✅' if corpus_ok else '❌'} Corpus PDF dans data/")
    st.markdown(f"{'✅' if index_ok  else '⏳'} Index FAISS")
    if not groq_ok:
        st.error("Ajoutez votre clé dans .env :\nGROQ_API_KEY=gsk_...")

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>",
                unsafe_allow_html=True)

    # ── Rebuild FAISS ──
    if st.button("🔄 Reconstruire l'index FAISS", use_container_width=True):
        with st.spinner("🗂️ Reconstruction…"):
            try:
                if os.path.exists("faiss_index"):
                    shutil.rmtree("faiss_index")
                _ensure_index()
                st.success("Index FAISS reconstruit ✓")
                st.rerun()
            except Exception as exc:
                st.error(_classify_error(exc))

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>",
                unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:0 4px">
        <div style="display:flex;align-items:center;gap:8px;">
            <div style="width:28px;height:28px;border-radius:50%;background:#E0F7FA;
                        display:flex;align-items:center;justify-content:center;
                        font-size:12px;font-weight:600;color:#0077B6;">M</div>
            <div>
                <div style="font-size:13px;font-weight:500;">Docteur</div>
                <div style="font-size:11px;color:#888;">Utilisateur MediAgent</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MESSAGE DISPLAY
# ══════════════════════════════════════════════════════════════════════════════

messages_container = st.container()

with messages_container:
    if not st.session_state["messages"]:
        st.markdown("""
        <div class="welcome-container">
            <div class="welcome-logo">🏥</div>
            <div class="welcome-title">Bienvenue sur MediAgent</div>
            <div class="welcome-sub">
                Je raisonne avant de répondre : j'analyse les documents médicaux,
                les manuels cliniques et les articles ArXiv pour fournir des réponses sûres.
            </div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        suggestions = [
            "Quels sont les symptômes du diabète de type 2 ?",
            "Explique comment fonctionne l'ibuprofène",
            "Trouve des articles de recherche sur les vaccins ARNm",
            "Recommande des manuels sur la neurochirurgie",
        ]
        for i, sug in enumerate(suggestions):
            with (col1 if i % 2 == 0 else col2):
                if st.button(sug, use_container_width=True, key=f"sug_{i}"):
                    st.session_state["pending_input"] = sug

    else:
        for msg in st.session_state["messages"]:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="user-msg">
                    <div class="user-bubble">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

            else:
                route = msg.get("route", "rag")
                tag   = _route_tag(route)

                st.markdown(f"""
                <div class="ai-msg">
                    <div class="ai-avatar">🏥</div>
                    <div>
                        <div class="ai-bubble">{msg["content"]}</div>
                        {tag}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Agent Thoughts expander ──────────────────────────────────
                thoughts = msg.get("thoughts", [])
                if thoughts:
                    with st.expander("🧠 Raisonnement de l'agent"):
                        for step in thoughts:
                            st.markdown(step)

                # ── Wikipedia source link ────────────────────────────────────
                wiki_url = msg.get("wiki_url", "")
                if wiki_url:
                    st.markdown(
                        f"<small>🔗 Source Wikipedia : <a href='{wiki_url}' target='_blank'>"
                        f"{wiki_url}</a></small>",
                        unsafe_allow_html=True,
                    )

                # ── Open Library book count ──────────────────────────────────
                ol_count = msg.get("ol_count", 0)
                if ol_count and ol_count > 0:
                    st.markdown(
                        f"<small>📖 Open Library : **{ol_count}** manuel(s) médical(aux) trouvé(s) "
                        f"— voir Raisonnement de l'agent pour plus de détails</small>",
                        unsafe_allow_html=True,
                    )

                # ── ArXiv paper count ────────────────────────────────────────
                arxiv_count = msg.get("arxiv_count", 0)
                if arxiv_count and arxiv_count > 0:
                    st.markdown(
                        f"<small>🎓 ArXiv : **{arxiv_count}** article(s) médical(aux) trouvé(s) "
                        f"— voir Raisonnement de l'agent pour plus de détails</small>",
                        unsafe_allow_html=True,
                    )

                # ── Medical Disclaimer ───────────────────────────────────────
                disclaimer = msg.get("disclaimer", "")
                if disclaimer:
                    st.warning(disclaimer)

                # ── Keyword pills ────────────────────────────────────────────
                kws = msg.get("keywords", [])
                if kws:
                    pills = "".join(
                        f'<span class="kw-pill">{kw}</span>' for kw in kws
                    )
                    st.markdown(
                        f"<div style='margin-top:6px'>🔑 {pills}</div>",
                        unsafe_allow_html=True,
                    )


# ══════════════════════════════════════════════════════════════════════════════
#  INPUT FORM
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    col_input, col_btn = st.columns([9, 1])
    with col_input:
        user_input = st.text_input(
            "",
            placeholder="Posez une question médicale...",
            label_visibility="collapsed",
            key="user_input_field",
        )
    with col_btn:
        submitted = st.form_submit_button("↑ Envoyer", use_container_width=True)

st.caption(
    "MediAgent utilise le RAG · PDFs Médicaux · Wikipedia · Open Library · ArXiv · Groq Llama 3"
)


# ══════════════════════════════════════════════════════════════════════════════
#  MESSAGE PROCESSING
# ══════════════════════════════════════════════════════════════════════════════

final_input = None
if submitted and user_input:
    final_input = user_input
elif "pending_input" in st.session_state:
    final_input = st.session_state.pop("pending_input")

if final_input:
    # ── 1. Store user message ─────────────────────────────────────────────────
    st.session_state["messages"].append({"role": "user", "content": final_input})

    # ── 2. Ensure FAISS index exists ──────────────────────────────────────────
    if not os.path.exists("faiss_index"):
        # We need a medical PDF to be uploaded ideally. If not, it crashes or falls back to Wikipedia
        with st.spinner("⏳ Construction de l'index FAISS (première fois)…"):
            try:
                _ensure_index()
            except Exception as exc:
                st.session_state["messages"].append({
                    "role": "assistant", "content": "Veuillez d'abord télécharger un document médical dans la barre latérale.",
                    "route": "direct", "thoughts": [], "wiki_url": "", "keywords": [],
                })
                st.rerun()

    # ── 3. Build chat history (exclude last user msg to avoid doubling) ────────
    chat_history = build_chat_history(st.session_state["messages"][:-1])

    # ── 4. Launch agent ───────────────────────────────────────────────────────
    token_q, meta, thread = run_agent(
        question=final_input,
        chat_history=chat_history,
        k=st.session_state["agent_k"],
        temperature=st.session_state["agent_temp"],
    )

    # ── 5. Stream tokens ──────────────────────────────────────────────────────
    def _token_gen():
        while True:
            tok = token_q.get()
            if tok is None:
                break
            yield tok

    with st.spinner("🤔 MediAgent réfléchit…"):
        try:
            streamed_text = st.write_stream(_token_gen())
        except Exception as stream_exc:
            streamed_text = ""
            meta["error"] = stream_exc
            
    # Append the disclaimer to the streamed text if one was generated
    if meta.get("disclaimer"):
        # We stream the main text, but the disclaimer is added to the session_state separately
        # so that it gets rendered as an st.warning() badge on reload
        pass

    thread.join(timeout=120)

    # ── 6. Persist result ─────────────────────────────────────────────────────
    if meta.get("error"):
        st.session_state["messages"].append({
            "role": "assistant",
            "content": _classify_error(meta["error"]),
            "route": "rag",
            "thoughts": meta.get("thoughts", []),
            "wiki_url": "",
            "keywords": [],
        })
    else:
        st.session_state["messages"].append({
            "role": "assistant",
            "content": streamed_text or "",
            "route":    meta.get("route", "rag"),
            "thoughts": meta.get("thoughts", []),
            "wiki_url": meta.get("wiki_url", ""),
            "keywords": meta.get("keywords", []),
            "ol_count": meta.get("ol_count", 0),
            "arxiv_count": meta.get("arxiv_count", 0),
            "disclaimer": meta.get("disclaimer", ""),
        })

    st.rerun()