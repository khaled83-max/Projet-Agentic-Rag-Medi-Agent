"""
app.py — EduAgent v2
─────────────────────────────────────────────────────────────────────────────
Changements vs version originale :
  1. Mémoire conversationnelle : ConversationBufferMemory stockée dans
     st.session_state["memory"] et réutilisée entre les échanges.
  2. Sliders fonctionnels : k et temp sont détectés à chaque rendu ;
     si l'une des valeurs change, l'agent est reconstruit immédiatement.
  3. Détection de source fiable : on lit st.session_state["last_tool_used"]
     écrit par SourceTrackingCallback (plus de keyword matching fragile).
  4. Streaming token par token : st.write_stream() consomme la queue
     renvoyée par build_agent() — l'invocation se fait dans un thread
     pour ne pas bloquer le générateur Streamlit.
  5. Gestion d'erreurs granulaire : erreur API, réseau, corpus vide, FAISS.
  6. Bouton "Reconstruire l'index FAISS" dans la sidebar.
  7. Le CSS d'origine est conservé à l'identique.
─────────────────────────────────────────────────────────────────────────────
"""

import os
import shutil
import queue
import threading

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="EduAgent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS identique à l'original ───
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ─── Sidebar ─── */
[data-testid="stSidebar"] {
    background-color: #f9f9f8;
    border-right: 1px solid #e8e8e6;
    padding-top: 0;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 0;
}

/* ─── Main area ─── */
.main .block-container {
    padding: 0;
    max-width: 100%;
}

/* ─── Hide default Streamlit elements ─── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ─── Messages ─── */
.user-msg {
    display: flex;
    justify-content: flex-end;
    margin: 12px 0;
}
.user-bubble {
    background: #534AB7;
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    max-width: 72%;
    font-size: 14px;
    line-height: 1.65;
}
.ai-msg {
    display: flex;
    gap: 12px;
    align-items: flex-start;
    margin: 12px 0;
}
.ai-avatar {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #EEEDFE;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
    margin-top: 2px;
    border: 1px solid #e0defc;
}
.ai-bubble {
    background: #f5f5f3;
    border: 1px solid #e8e8e6;
    padding: 12px 16px;
    border-radius: 4px 18px 18px 18px;
    max-width: 72%;
    font-size: 14px;
    line-height: 1.7;
    color: #1a1a1a;
}
.source-tag {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 8px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 500;
    margin-top: 8px;
}
.source-rag { background: #EAF3DE; color: #27500A; }
.source-wiki { background: #E6F1FB; color: #0C447C; }
.source-both { background: #F5F0FF; color: #3C3489; }

/* ─── Welcome screen ─── */
.welcome-container {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 80px 40px;
    text-align: center;
}
.welcome-logo {
    font-size: 48px;
    margin-bottom: 16px;
}
.welcome-title {
    font-size: 24px;
    font-weight: 600;
    color: #1a1a1a;
    margin-bottom: 8px;
}
.welcome-sub {
    font-size: 15px;
    color: #666;
    max-width: 400px;
    line-height: 1.6;
    margin-bottom: 32px;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_index():
    """Construit l'index FAISS si absent. Lève une exception explicite si corpus vide."""
    from ingestion.loader import load_documents
    from ingestion.chunker import chunk_documents
    from rag.vector_store import build_vectorstore

    # Vérification corpus
    if not os.path.exists("data") or not any(
        f.endswith(".pdf") for f in os.listdir("data")
    ):
        raise FileNotFoundError("Aucun PDF trouvé dans data/. Ajoutez vos cours.")

    docs = load_documents("data/")
    if not docs:
        raise ValueError("Les PDFs trouvés sont vides ou illisibles.")

    chunks = chunk_documents(docs)
    build_vectorstore(chunks)


def _build_agent_cached(k: int, temperature: float):
    """
    Construit l'agent avec les paramètres courants.
    Stocke chain, memory et token_queue dans session_state.
    """
    from agent.orchestrator import build_agent

    # Assurer que l'index existe
    if not os.path.exists("faiss_index"):
        _ensure_index()

    chain, memory, token_q = build_agent(k=k, temperature=temperature)
    st.session_state["agent"]     = chain
    st.session_state["memory"]    = memory
    st.session_state["token_q"]   = token_q
    st.session_state["agent_k"]   = k
    st.session_state["agent_temp"] = temperature


def _classify_error(e: Exception) -> str:
    """Retourne un message d'erreur lisible selon le type d'exception."""
    msg = str(e).lower()
    if "api" in msg and ("key" in msg or "auth" in msg or "401" in msg):
        return "❌ **Clé API invalide.** Vérifiez votre `GROQ_API_KEY` dans le fichier `.env`."
    if "timeout" in msg or "connection" in msg or "network" in msg or "503" in msg:
        return "🌐 **Problème de connexion.** Vérifiez votre accès Internet et réessayez."
    if "faiss" in msg or "index" in msg or "deserializ" in msg:
        return (
            "🗂️ **Index FAISS corrompu.** "
            "Cliquez sur **🔄 Reconstruire l'index FAISS** dans la barre latérale."
        )
    if "no pdf" in msg or "aucun pdf" in msg or "vide" in msg:
        return "📂 **Aucun PDF trouvé dans `data/`.** Ajoutez vos cours puis relancez."
    return f"⚠️ Erreur inattendue : {e}"


# ══════════════════════════════════════════════════════════════════════════════
#  INITIALISATION SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════

if "messages"    not in st.session_state: st.session_state["messages"]    = []
if "agent"       not in st.session_state: st.session_state["agent"]       = None
if "memory"      not in st.session_state: st.session_state["memory"]      = None
if "token_q"     not in st.session_state: st.session_state["token_q"]     = None
if "agent_k"     not in st.session_state: st.session_state["agent_k"]     = 4
if "agent_temp"  not in st.session_state: st.session_state["agent_temp"]  = 0.0
if "last_tool_used" not in st.session_state: st.session_state["last_tool_used"] = "rag"


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    # En-tête
    st.markdown("""
    <div style="padding:20px 16px 12px; border-bottom:1px solid #e8e8e6;">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:16px;">
            <div style="width:32px;height:32px;border-radius:50%;background:#534AB7;display:flex;align-items:center;justify-content:center;font-size:15px;">🎓</div>
            <div>
                <div style="font-size:14px;font-weight:600;color:#1a1a1a;">EduAgent</div>
                <div style="font-size:11px;color:#888;">Llama 3 · Groq</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='padding:12px 16px 4px;font-size:11px;color:#999;text-transform:uppercase;letter-spacing:.06em;font-weight:500'>Conversation</div>", unsafe_allow_html=True)

    # Bouton : nouvelle conversation (réinitialise aussi la mémoire)
    if st.button("✏️  Nouvelle conversation", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["agent"]    = None   # force rebuild avec nouvelle mémoire
        st.session_state["memory"]   = None
        st.session_state["token_q"]  = None
        st.session_state["last_tool_used"] = "rag"
        st.rerun()

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>", unsafe_allow_html=True)

    # ── Paramètres ──
    with st.expander("⚙️ Paramètres"):
        k    = st.slider("Chunks récupérés (top-k)", 1, 8, st.session_state["agent_k"])
        temp = st.slider("Température LLM", 0.0, 1.0, st.session_state["agent_temp"], 0.1)
        st.caption("Température 0 = réponses précises")

    # Détection changement de sliders → reconstruction de l'agent
    params_changed = (
        k    != st.session_state["agent_k"] or
        temp != st.session_state["agent_temp"]
    )
    if params_changed and st.session_state["agent"] is not None:
        with st.spinner("🔄 Mise à jour des paramètres…"):
            try:
                _build_agent_cached(k, temp)
                st.success("Paramètres appliqués ✓")
            except Exception as e:
                st.error(_classify_error(e))

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>", unsafe_allow_html=True)

    # ── Statut système ──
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

    # ── Bouton reconstruction FAISS ──
    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>", unsafe_allow_html=True)
    if st.button("🔄 Reconstruire l'index FAISS", use_container_width=True):
        with st.spinner("🗂️ Reconstruction de l'index…"):
            try:
                if os.path.exists("faiss_index"):
                    shutil.rmtree("faiss_index")
                _ensure_index()
                # Invalider l'agent pour qu'il soit reconstruit avec le nouvel index
                st.session_state["agent"]  = None
                st.session_state["memory"] = None
                st.session_state["token_q"] = None
                st.success("Index FAISS reconstruit ✓")
                st.rerun()
            except Exception as e:
                st.error(_classify_error(e))

    st.markdown("<hr style='border:none;border-top:1px solid #e8e8e6;margin:12px 0'>", unsafe_allow_html=True)

    # Profil utilisateur
    st.markdown("""
    <div style="padding:0 4px">
        <div style="display:flex;align-items:center;gap:8px;">
            <div style="width:28px;height:28px;border-radius:50%;background:#EEEDFE;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600;color:#534AB7;">E</div>
            <div>
                <div style="font-size:13px;font-weight:500;">Étudiant</div>
                <div style="font-size:11px;color:#888;">IA Générative 2024-25</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  AFFICHAGE DES MESSAGES
# ══════════════════════════════════════════════════════════════════════════════

messages_container = st.container()

with messages_container:
    if not st.session_state["messages"]:
        # Écran d'accueil
        st.markdown("""
        <div class="welcome-container">
            <div class="welcome-logo">🎓</div>
            <div class="welcome-title">Comment puis-je vous aider ?</div>
            <div class="welcome-sub">Je réponds à vos questions sur les cours d'IA, Machine Learning et Deep Learning, en cherchant dans votre corpus ou sur Wikipedia.</div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        suggestions = [
            "Explique le pipeline RAG",
            "Comment fonctionnent les embeddings ?",
            "Différence FAISS vs ChromaDB",
            "Qu'est-ce qu'un agent LangChain ?",
        ]
        for i, suggestion in enumerate(suggestions):
            col = col1 if i % 2 == 0 else col2
            with col:
                if st.button(suggestion, use_container_width=True, key=f"sug_{i}"):
                    st.session_state["pending_input"] = suggestion

    else:
        # Historique des messages
        for msg in st.session_state["messages"]:
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="user-msg">
                    <div class="user-bubble">{msg["content"]}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                tool = msg.get("tool", "rag")
                if tool == "rag":
                    tag = '<span class="source-tag source-rag">📚 Cours</span>'
                elif tool == "wiki":
                    tag = '<span class="source-tag source-wiki">🌐 Wikipedia</span>'
                else:
                    tag = '<span class="source-tag source-both">🔀 Cours + Wikipedia</span>'

                st.markdown(f"""
                <div class="ai-msg">
                    <div class="ai-avatar">🎓</div>
                    <div>
                        <div class="ai-bubble">{msg["content"]}</div>
                        {tag}
                    </div>
                </div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  ZONE DE SAISIE
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    col_input, col_btn = st.columns([9, 1])
    with col_input:
        user_input = st.text_input(
            "",
            placeholder="Pose ta question sur les cours...",
            label_visibility="collapsed",
            key="user_input_field"
        )
    with col_btn:
        submitted = st.form_submit_button("↑ Envoyer", use_container_width=True)

st.caption("EduAgent utilise vos cours + Wikipedia • Les réponses sont basées sur votre corpus")


# ══════════════════════════════════════════════════════════════════════════════
#  TRAITEMENT DU MESSAGE
# ══════════════════════════════════════════════════════════════════════════════

final_input = None
if submitted and user_input:
    final_input = user_input
elif "pending_input" in st.session_state:
    final_input = st.session_state.pop("pending_input")

if final_input:
    # Ajouter le message utilisateur à l'historique
    st.session_state["messages"].append({"role": "user", "content": final_input})

    # ── Chargement/reconstruction de l'agent si nécessaire ──
    if st.session_state["agent"] is None:
        with st.spinner("⏳ Chargement d'EduAgent…"):
            try:
                _build_agent_cached(k, temp)
            except FileNotFoundError as e:
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": _classify_error(e),
                    "tool": "rag",
                })
                st.rerun()
            except Exception as e:
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": _classify_error(e),
                    "tool": "rag",
                })
                st.rerun()

    # ── Remise à zéro de l'outil détecté pour ce tour ──
    st.session_state["last_tool_used"] = "rag"

    # ── Invocation en streaming ──
    chain   = st.session_state["agent"]
    token_q = st.session_state["token_q"]

    # Générateur qui consomme la queue token par token
    def token_generator():
        while True:
            token = token_q.get()
            if token is None:
                break
            yield token

    # L'invocation de la chaîne bloque jusqu'à la fin → on la lance dans un thread
    invoke_result = {}
    invoke_error  = {}

    def _invoke():
        try:
            result = chain.invoke({"question": final_input})
            invoke_result["answer"] = (
                result.get("answer") or result.get("result") or str(result)
            )
        except Exception as exc:
            invoke_error["error"] = exc
            token_q.put(None)   # libère le générateur

    thread = threading.Thread(target=_invoke, daemon=True)
    thread.start()

    # Affichage en streaming dans la zone de réponse
    st.markdown("""
    <div class="ai-msg">
        <div class="ai-avatar">🎓</div>
        <div style="width:100%">
    """, unsafe_allow_html=True)

    with st.spinner("🤔 L'agent réfléchit…"):
        try:
            streamed_text = st.write_stream(token_generator())
        except Exception as stream_err:
            streamed_text = ""
            invoke_error["error"] = stream_err

    st.markdown("</div></div>", unsafe_allow_html=True)

    thread.join(timeout=120)

    # ── Gestion des erreurs granulaire ──
    if "error" in invoke_error:
        error_msg = _classify_error(invoke_error["error"])
        st.session_state["messages"].append({
            "role": "assistant",
            "content": error_msg,
            "tool": "rag",
        })
    else:
        # Réponse complète (on utilise le texte streamé, plus fiable)
        answer = streamed_text or invoke_result.get("answer", "")
        tool_used = st.session_state.get("last_tool_used", "rag")

        st.session_state["messages"].append({
            "role": "assistant",
            "content": answer,
            "tool": tool_used,
        })

    st.rerun()