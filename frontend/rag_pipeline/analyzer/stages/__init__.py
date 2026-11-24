"""
The result of each of the 7 stages, one file each (same names as the backend's
analyzer/stages/): show_<stage>(result). SHOW maps a stage name to it.
"""

import streamlit as st

from rag_pipeline.analyzer.stages.chunking import show_chunking
from rag_pipeline.analyzer.stages.embedding import show_embedding
from rag_pipeline.analyzer.stages.evals import show_evals
from rag_pipeline.analyzer.stages.guardrails import show_guardrails
from rag_pipeline.analyzer.stages.retrieval import show_retrieval
from rag_pipeline.analyzer.stages.source import show_source
from rag_pipeline.analyzer.stages.vector_store import show_vector_store
from rag_pipeline.utils.rendering import display


def show_params(params):
    """The values the user selected for a stage, as one caption line."""
    if not params:
        return
    shown = {k: v for k, v in params.items() if k not in ("questions",) and v not in ("", None, [])}
    if shown:
        st.caption("⚙️ **Your settings:** " + " · ".join(
            f"{k.replace('_', ' ')} = {display(v)}" for k, v in shown.items()))


SHOW = {"source": show_source, "chunking": show_chunking, "embedding": show_embedding,
        "vector_store": show_vector_store,
        "evals": show_evals, "guardrails": show_guardrails, "retrieval": show_retrieval}
