"""
agent/memory.py — EduAgent v3
Conversational memory helpers — fully decoupled from Streamlit.
"""
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


def build_chat_history(messages: list[dict]) -> list[BaseMessage]:
    """
    Convert st.session_state["messages"] list of dicts into LangChain
    BaseMessage objects for use in LCEL prompt templates.
    """
    history: list[BaseMessage] = []
    for msg in messages:
        role = msg.get("role", "")
        if role == "user":
            history.append(HumanMessage(content=msg["content"]))
        elif role == "assistant":
            history.append(AIMessage(content=msg["content"]))
    return history
