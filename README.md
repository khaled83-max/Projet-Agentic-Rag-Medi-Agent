# 🏥 MediAgent

MediAgent is an **AI Medical Assistant powered by RAG (Retrieval-Augmented Generation)**. It analyzes medical documents, clinical guidelines, and textbooks to answer health-related questions safely, professionally, and without hallucination. 

It is designed to be fully local, ensuring that your data stays on your machine.

## Features
- **Medical RAG**: Upload medical PDFs (e.g. "The Gale Encyclopedia of Medicine", clinical references) and query them directly.
- **Smart Orchestration**: If the answer isn't in your documents, it automatically searches **Wikipedia**, **Open Library**, or **ArXiv** for medical papers.
- **Medical Disclaimer**: Automatically attaches a professional disclaimer to any medical answer.
- **Modern UI**: Clean and minimal medical interface (white and blue theme).

## Architecture
- **LLM**: Groq (Llama 3.1 8B Instant)
- **Embeddings**: Sentence Transformers (`all-MiniLM-L6-v2`) via HuggingFace
- **Vector Store**: FAISS
- **Agent Router**: LangChain custom 5-step MCP-like logic
- **UI**: Streamlit

## Setup Instructions

1. **Clone the repository** and navigate to the folder.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=gsk_your_key_here
   ```
4. **Add Medical Documents**:
   Place your medical PDFs (e.g. `The_Gale_Encyclopedia_of_Medicine.pdf`) into the `data/` folder.
5. **Run the App**:
   ```bash
   streamlit run app.py
   ```
   The FAISS index will be built automatically upon first run or by clicking "Rebuild FAISS index" in the sidebar.

## Usage
Simply type a question like "What are the symptoms of diabetes type 2?". The agent will parse your PDFs, consult external medical sources if necessary, provide an answer, and show you exactly what sources and reasoning it used.

*⚠️ Disclaimer: MediAgent is for educational purposes only and is not a substitute for professional medical advice.*
