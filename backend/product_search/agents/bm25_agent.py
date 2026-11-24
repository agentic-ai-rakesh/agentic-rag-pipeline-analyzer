"""
BM25 agent: keyword ranking where rare, specific words count more than common ones.
"""

from product_search.agents.common import TITLES, run_technique

NAME = "bm25_agent"
TECHNIQUE = "bm25"
TITLE = TITLES[TECHNIQUE]


def run(state):
    """LangGraph node."""
    return run_technique(state, TECHNIQUE)
