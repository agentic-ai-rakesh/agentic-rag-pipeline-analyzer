"""Styles and small renderers used by both RAG pages."""

import streamlit as st

# The highlighted question / prompt label.
RAG_CSS = """
.rag-highlight {
    background: #fff4d6; border-left: 5px solid #f5a623; border-radius: 6px;
    padding: 8px 12px; margin-bottom: 4px; font-weight: 700; font-size: 1.05rem; color: #5c3d00;
}
"""

CHECK_ICONS = {"pass": "✅ pass", "fixed": "🛠️ fixed", "warn": "⚠️ warn", "block": "⛔ block"}


def apply_styles(extra=""):
    """The shared CSS plus a page's own."""
    st.markdown(f"<style>{RAG_CSS}{extra}</style>", unsafe_allow_html=True)


def display(value):
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value)


def chunk_card(item, flags=True):
    """One retrieved chunk: rank, source, scores, what was masked, its text."""
    with st.container(border=True):
        st.markdown(f"**[{item['rank']}] {item['source']}** — similarity "
                    f"`{item['similarity']:.3f}` · rerank `{item['rerank_score']:.3f}`")
        if item["redactions"]:
            st.caption(f"🔒 Masked: {', '.join(item['redactions'])}")
        for flag in (item.get("flags") or []) if flags else []:
            st.warning(f"This chunk {flag}")
        st.write(item["text"])
