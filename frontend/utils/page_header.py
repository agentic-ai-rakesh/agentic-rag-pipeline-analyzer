"""
The header shared by the pages: a small title bar frozen at the top of the page
(it stays visible while the page scrolls), with a button right after the title that
switches to the other page, so users can go back and forth.
"""

import streamlit as st

STYLE = """<style>
/* No blank space above the title: also hide the empty rows that only carry <style>. */
[data-testid="stMainBlockContainer"] { padding-top: 3.9rem; }  /* starts just below the 60px toolbar */
[data-testid="stElementContainer"]:has(style):not(:has(p, img, svg, canvas, iframe, button, input, textarea, table, h1, h2, h3)) { display: none; }
/* Title bar: small, and frozen just below Streamlit's 60px toolbar while the page scrolls.
   Sticky goes on its wrapper, whose parent spans the whole column. */
[data-testid="stLayoutWrapper"]:has(> .st-key-page_title_bar) {
    position: sticky; top: 3.75rem; z-index: 50;
    background: var(--background-color, #ffffff);
    padding: 2px 0 6px;
    border-bottom: 1px solid rgba(49, 51, 63, 0.12);
}
.rag-title { font-size: 1.3rem; font-weight: 700; line-height: 1.6; white-space: nowrap; }
.rag-subtitle { font-size: 0.8rem; color: rgba(49, 51, 63, 0.6); line-height: 1.3; margin-top: -2px; }
/* The switch-page button: a clean outlined pill next to the title. */
.st-key-page_title_bar [data-testid="stPageLink"] a {
    border: 1px solid rgba(49, 51, 63, 0.2); border-radius: 999px; padding: 2px 12px;
    background: #f7f8fb; text-decoration: none;
}
.st-key-page_title_bar [data-testid="stPageLink"] a:hover { border-color: #ff4b4b; background: #fff; }
.st-key-page_title_bar [data-testid="stPageLink"] p { font-size: 0.85rem; }
</style>"""


# Every page, in the order its button appears in the title bar.
# Paths are relative to frontend/app.py, the Streamlit entry point.
PAGES = [("rag_pipeline/analyzer/rag_page.py", "RAG Pipeline Analyzer", "📄"),
         ("rag_pipeline/chat/ask_page.py", "Query/Prompt", "💬"),
         ("lang_smith/watch_page.py", "Pipeline Watch", "📈"),
         ("product_search/product_page.py", "Product search", "🛍️")]


def title_bar(title, subtitle, current):
    """
    The frozen title bar: the page title, then a button for each other page (same
    order and look on every page), and a one-line subtitle. `current` = this page's file.
    """
    st.markdown(STYLE, unsafe_allow_html=True)
    with st.container(key="page_title_bar"):
        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
            st.markdown(f'<div class="rag-title">{title}</div>', unsafe_allow_html=True, width="content")
            for page, label, icon in PAGES:
                if page != current:
                    st.page_link(page, label=label, icon=icon, width="content")
        st.markdown(f'<div class="rag-subtitle">{subtitle}</div>', unsafe_allow_html=True)
