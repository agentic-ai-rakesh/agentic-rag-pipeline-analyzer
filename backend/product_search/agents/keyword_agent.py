"""
Keyword agent: exact word match (cosine of word counts). Fast and literal: finds only
products that share the request's words, such as a model or brand name.
"""

from product_search.agents.common import TITLES, run_technique

NAME = "keyword_agent"
TECHNIQUE = "keyword"
TITLE = TITLES[TECHNIQUE]


def run(state):
    """LangGraph node."""
    return run_technique(state, TECHNIQUE)
