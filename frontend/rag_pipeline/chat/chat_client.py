"""The Query/Prompt page's API: /rag/ask and the chat history (/rag/chats)."""

import time

import requests
import streamlit as st

from utils.api_client import API_URL, error_detail

ASK_URL = f"{API_URL}/rag/ask"


CHATS_URL = f"{API_URL}/rag/chats"


def load_chat(chat_id):
    """Open a saved session: its questions, answers, parameters and timings."""
    response = requests.get(f"{CHATS_URL}/{chat_id}", timeout=15)
    if not response.ok:
        st.sidebar.error(error_detail(response))
        return
    data = response.json()
    st.session_state.ask_chat_id = chat_id
    st.session_state.ask_chat = [{"query": t["query"], "params": t["params"], "answer": t["answer"],
                                  "timing": t["timing"], "created_at": t.get("created_at")}
                                 for t in data["turns"]]
    st.session_state.ask_answer = data["turns"][-1]["answer"] if data["turns"] else None
    st.session_state.ask_ready_at = time.time()


def new_chat():
    for key in ("ask_chat_id", "ask_chat", "ask_answer"):
        st.session_state.pop(key, None)
    st.session_state.ask_ready_at = time.time()
