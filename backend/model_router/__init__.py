"""
Model router: every LLM call of both apps (RAG pipeline and product search) goes
through here.

    models.json         the models: ChatGPT, Claude, Gemini, Llama; lite and large tiers
    registry.py         which models exist and which are usable now
    client.py           one LLM call (LiteLLM): timeouts, reasoning budget, tokens, cost, tracing
    router.py           auto routing (a lite router model, or rules) and the fallback order
    parsing.py          reading the JSON a model was asked for
    prompting.py        prompt template -> chat messages
    prompts/            the router's own prompt
    langchain_model.py  a LangChain chat model over client.call, for the LangGraph agents
"""

from model_router.client import call, warm_up
from model_router.errors import LLMError
from model_router.langchain_model import RouterChatModel, chat_model
from model_router.parsing import parse_json
from model_router.prompting import prompt_messages
from model_router.registry import get_model, list_models, load_models
from model_router.router import (AUTO, COMPLEX_WORDS, FALLBACK_ORDER, ROUTER_MODEL, decision_for, route,
                                 route_by_rules)

__all__ = ["AUTO", "COMPLEX_WORDS", "FALLBACK_ORDER", "LLMError", "ROUTER_MODEL", "RouterChatModel", "call",
           "chat_model", "decision_for", "get_model", "list_models", "load_models", "parse_json", "prompt_messages", "route",
           "route_by_rules", "warm_up"]
