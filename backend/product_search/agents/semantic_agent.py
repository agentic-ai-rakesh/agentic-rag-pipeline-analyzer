"""
Semantic agent: matches by meaning with sentence-transformers embeddings in a FAISS
index, so "earphones" finds headphones and "sneakers" finds running shoes.
"""

from product_search.agents.common import TITLES, run_technique

NAME = "semantic_agent"
TECHNIQUE = "semantic"
TITLE = TITLES[TECHNIQUE]


def run(state):
    """LangGraph node."""
    return run_technique(state, TECHNIQUE)
