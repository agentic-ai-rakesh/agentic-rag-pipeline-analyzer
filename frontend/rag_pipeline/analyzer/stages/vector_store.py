"""Stage 4, Vector store: the FAISS index, recall and where it was saved."""

from pathlib import Path

import streamlit as st



def show_vector_store(result):
    cols = st.columns(4)
    cols[0].metric("Index", f"FAISS {result['index_type']}")
    cols[1].metric("Vectors", result["vectors"])
    cols[2].metric("Dimensions", result["dimension"])
    cols[3].metric("Recall@10", f"{result['recall_at_10']:.0%}",
                   help="Share of the exact 10 nearest chunks this index returns (100% = exact).")
    where = (f"loaded from {result['loaded_from']}" if result.get("loaded_from") else
             f"saved as {Path(result['saved']['index']).stem}" if result.get("saved") else "not saved")
    st.caption(f"Built in {result['build_seconds']} s · {result['size_bytes'] / 1e6:.2f} MB · {where}")
    if result.get("warning"):
        st.warning(result["warning"])
