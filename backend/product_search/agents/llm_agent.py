"""
LLM search agent: hybrid candidates within the request's limits ("under $40", "in
stock"), then an LLM picks the best with a reason each (prompts/llm_search_prompt.py).
The model is the one chosen, or picked by the model router (model_router).
"""

from product_search.agents.common import TITLES, run_technique

NAME = "llm_agent"
TECHNIQUE = "llm"
TITLE = TITLES[TECHNIQUE]


def run(state):
    """LangGraph node."""
    return run_technique(state, TECHNIQUE)
