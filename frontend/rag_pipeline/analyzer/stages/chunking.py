"""Stage 2, Chunking: chunk counts, sizes and the first chunks."""

import streamlit as st



def show_chunking(result):
    stats = result["words_per_chunk"]
    cols = st.columns(4)
    cols[0].metric("Chunks", result["chunks"])
    cols[1].metric("Min words", stats["min"])
    cols[2].metric("Avg words", stats["avg"])
    cols[3].metric("Max words", stats["max"])
    if len(result["per_document"]) > 1:
        st.table(result["per_document"])
    st.markdown("**First chunks**")
    for chunk in result["preview"]:
        st.caption(f"Chunk {chunk['index']} · {chunk['source']} · {chunk['words']} words")
        with st.container(height=120):
            st.text(chunk["text"])
