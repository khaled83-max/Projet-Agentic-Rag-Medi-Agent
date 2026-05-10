from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from rag.vector_store import load_vectorstore

def build_agent():
    vectorstore = load_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    llm = ChatGroq(
        model_name="llama-3.3-70b-versatile",  # ✅ nouveau modèle
        temperature=0
    )

    prompt = PromptTemplate.from_template("""
Utilise le contexte suivant pour répondre à la question.
Si tu ne sais pas, dis-le simplement.

Contexte: {context}
Question: {question}
Réponse:""")

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain