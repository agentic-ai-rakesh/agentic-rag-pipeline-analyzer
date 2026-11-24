"""Stage 1, Document: the documents read, or the saved index loaded."""

import streamlit as st



def show_source(result):
    if result.get("loaded_index"):
        st.success(f"Loaded the saved index **{result['loaded_index']}**: chunking, embeddings "
                   "and the vector store come from it.")
        if result.get("note"):
            st.caption(result["note"])
    st.table([{"Source": doc["name"], "Words": f"{doc['words']:,}",
               "Characters": f"{doc['characters']:,}"} for doc in result["documents"]])
