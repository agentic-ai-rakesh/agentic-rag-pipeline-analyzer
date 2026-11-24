"""
Streamlit UI entry point: routes between the three pages, each at its own URL.

    /          RAG Pipeline Analyzer (step-by-step)  (rag_pipeline/analyzer/rag_page.py)
    /ask       Query/Prompt: ask a finished pipeline  (rag_pipeline/chat/ask_page.py)
    /watch     Pipeline Watch: LangSmith traces       (lang_smith/watch_page.py)
    /product   Product search over MongoDB            (product_search/product_page.py)

All pages call the FastAPI backend (backend/main.py) and never import backend code.

Usage, from the repo root (start the API first):
    make api      # or: .venv/bin/python -m uvicorn main:app --app-dir backend
    make ui       # or: .venv/bin/python -m streamlit run frontend/app.py

Set API_URL in .env if the API is not on http://localhost:8000.
"""

import streamlit as st

# Each st.Page below sets its own browser-tab title and icon.
st.set_page_config(layout="wide")

# Hidden navigation: each page links to the others at its top right instead.
page = st.navigation(
    [
        st.Page("rag_pipeline/analyzer/rag_page.py", title="RAG Pipeline Analyzer", icon="📄", default=True),
        st.Page("rag_pipeline/chat/ask_page.py", title="Query/Prompt", icon="💬", url_path="ask"),
        st.Page("product_search/product_page.py", title="Product", icon="🛍️", url_path="product"),
        st.Page("lang_smith/watch_page.py", title="Pipeline Watch", icon="📈", url_path="watch"),
    ],
    position="hidden",
)
page.run()
