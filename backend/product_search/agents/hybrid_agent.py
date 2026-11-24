"""
Hybrid agent: BM25 and semantic rankings fused by rank (RRF), keeping exact names
strong while also matching by meaning.
"""

from product_search.agents.common import TITLES, run_technique

NAME = "hybrid_agent"
TECHNIQUE = "hybrid"
TITLE = TITLES[TECHNIQUE]


def run(state):
    """LangGraph node."""
    return run_technique(state, TECHNIQUE)
