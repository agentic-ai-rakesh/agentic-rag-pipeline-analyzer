"""Stage 3, Embeddings: model, vector size, time."""

import streamlit as st



def show_embedding(result):
    cols = st.columns(4)
    cols[0].metric("Model", result["embedding"])
    cols[1].metric("Vector size", result["vector_size"])
    cols[2].metric("Chunks embedded", result["chunks_embedded"])
    cols[3].metric("Time", f"{result['seconds']} s")
