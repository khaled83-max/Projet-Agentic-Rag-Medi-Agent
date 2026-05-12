# EduAgent 🎓

An educational AI agent that combines **RAG** (Retrieval-Augmented Generation) with an **agentic reasoning loop** to answer questions about AI, Machine Learning, and Deep Learning courses.

---

## Architecture

```
projet_IA/
├── app.py                   # Streamlit UI — entry point
├── agent/
│   ├── orchestrator.py      # 5-step agentic loop (run_agent)
│   ├── router.py            # LLM query classifier (rag/wiki/both/direct)
│   ├── tools.py             # Internal: keyword extractor | External: Wikipedia
│   ├── generation.py        # LLM factory + 4 prompt templates
│   └── memory.py            # Chat history helpers
├── rag/
│   └── vector_store.py      # FAISS build + load (HuggingFace embeddings)
├── ingestion/
│   ├── loader.py            # PDF loading via PyPDFLoader
│   └── chunker.py           # RecursiveCharacterTextSplitter (800/100)
├── data/                    # ← Place your PDF course files here
├── faiss_index/             # Auto-generated FAISS index
└── .env                     # GROQ_API_KEY=gsk_...
```

### Agent Reasoning Loop (5 steps)

```
User Query
   │
   ▼
[Step 1] Router (llama-3.1-8b-instant)
   │   classifies → rag | wiki | both | direct
   ▼
[Step 2] FAISS MMR Retrieval     (if rag or both)
   │   top-k chunks, MMR re-ranking
   ▼
[Step 3] Wikipedia Search FR→EN  (if wiki or both)
   │   French first, English fallback
   ▼
[Step 4] Keyword Extraction      (if query asks for it)
   │   Internal TF-frequency tool, no extra deps
   ▼
[Step 5] LLM Generation (llama-3.3-70b-versatile)
         streamed token by token → Streamlit st.write_stream()
```

Every step is recorded as a **reasoning trace** visible in the "🧠 Raisonnement de l'agent" expander in the UI.

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure your API key
Create a `.env` file in the project root:
```
GROQ_API_KEY=gsk_your_key_here
```

### 3. Add your course PDFs
Drop PDF files into the `data/` directory:
```
data/
  Cours_IA_RAG.pdf
  Cours_Machine_Learning.pdf
  ...
```

### 4. Launch the application
```bash
streamlit run app.py
```

The FAISS index is built automatically on first launch.  
To rebuild it (after adding new PDFs), click **🔄 Reconstruire l'index FAISS** in the sidebar.

---

## Features

| Feature | Status |
|---|---|
| PDF loading + chunking | ✅ |
| FAISS vector store (build + load) | ✅ |
| MMR re-ranking | ✅ |
| Conversational memory | ✅ |
| Token streaming | ✅ |
| LLM-based query routing | ✅ **NEW** |
| Wikipedia search (FR + EN) | ✅ **NEW** |
| Keyword extraction tool | ✅ **NEW** |
| Agent reasoning trace UI | ✅ **NEW** |
| Dynamic k + temperature sliders | ✅ |
| Error handling + FAISS rebuild | ✅ |

---

## Tech Stack

- **LLM**: Groq API — `llama-3.3-70b-versatile` (generation), `llama-3.1-8b-instant` (routing)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB**: FAISS (CPU)
- **Framework**: LangChain 0.3+ (LCEL)
- **UI**: Streamlit
- **External tool**: Wikipedia (FR + EN)
