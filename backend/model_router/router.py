"""
Model routing, for both apps (the RAG pipeline's answers and the product LLM search).

    a model id    that model
    "auto"        the router model (LLM_ROUTER_MODEL, a lite model) reads the request and
                  the model list and picks one, with a reason. If it fails or picks an
                  unusable model, rules decide: complex requests (why/how/compare/analyse,
                  long, several parts) go to a large model, the rest to a lite one.
    decision_for  a decision made elsewhere (the orchestrator agents), in the same format.
FALLBACK_ORDER is the order to try when an auto-routed model fails, per tier.
"""

import os
import re
import time

from model_router.client import call
from model_router.errors import LLMError
from model_router.parsing import parse_json
from model_router.prompting import prompt_messages
from model_router.prompts.router_prompt import ROUTER_PROMPT
from model_router.registry import list_models

AUTO = "auto"
ROUTER_MODEL = os.getenv("LLM_ROUTER_MODEL", "gemini-lite")
FALLBACK_ORDER = {"lite": ["gemini-lite", "chatgpt-lite", "claude-lite", "llama-lite"],
                  "large": ["claude-large", "chatgpt-large", "gemini-large", "llama-large"]}
# Words that mark a request needing reasoning rather than a lookup.
COMPLEX_WORDS = re.compile(
    r"\b(why|how does|how do|how can|compare|comparison|difference|differ|versus|vs\.?|"
    r"analy[sz]e|explain|evaluate|pros and cons|advantages|disadvantages|trade-?offs?|"
    r"step by step|design|implement|code|impact|implications?|recommend|should)\b", re.I)


def route_by_rules(query, available_ids):
    """Large model for complex questions, lite for simple ones; returns (model id, reason)."""
    words = len(query.split())
    signals = []
    if COMPLEX_WORDS.search(query):
        signals.append(f"reasoning word “{COMPLEX_WORDS.search(query).group(0)}”")
    if words > 25:
        signals.append(f"{words} words")
    if query.count("?") > 1 or re.search(r"\b(and also|as well as)\b", query, re.I):
        signals.append("several parts")
    tier = "large" if signals else "lite"
    for model_id in FALLBACK_ORDER[tier] + FALLBACK_ORDER["lite" if tier == "large" else "large"]:
        if model_id in available_ids:
            reason = (f"Complex question ({', '.join(signals)}) → large model" if signals
                      else f"Simple question ({words} words, no reasoning words) → lite model")
            return model_id, reason
    raise LLMError("No model is usable: set OPENROUTER_API_KEY in .env or start Ollama.")




def route(query, model_id=AUTO, retrieved=0):
    """
    Decide the model. Returns {model, name, tier, family, mode, by, reason,
    router_model, seconds, usage, cost}: mode is manual or auto; by is user,
    llm (the router model decided) or rules (fallback).
    """
    models = list_models()
    by_id = {m["id"]: m for m in models}
    usable = [m for m in models if m["available"]]
    usable_ids = {m["id"] for m in usable}
    started = time.time()
    if model_id and model_id != AUTO:
        if model_id not in by_id:
            raise LLMError(f"Unknown model {model_id!r}.")
        if not by_id[model_id]["available"]:
            raise LLMError(f"{by_id[model_id]['name']} is not usable: {by_id[model_id]['why']}.")
        chosen, decision = by_id[model_id], {"mode": "manual", "by": "user",
                                             "reason": "Selected by you", "usage": None, "cost": None}
    else:
        decision = {"mode": "auto", "router_model": ROUTER_MODEL, "usage": None, "cost": None}
        choice, reason, by = None, "", "llm"
        if ROUTER_MODEL in usable_ids:
            listing = "\n".join(f'- {m["id"]} ({m["tier"]}, {m["family"]}): {m["description"]}'
                                for m in usable)
            try:
                text, usage, cost, _ = call(ROUTER_MODEL, prompt_messages(
                    ROUTER_PROMPT, models=listing, question=query, retrieved=retrieved),
                    max_tokens=120, temperature=0.0, json_mode=True)
                decision.update(usage=usage, cost=cost)
                picked = parse_json(text)
                if picked.get("model") in usable_ids:
                    choice, reason = picked["model"], str(picked.get("reason", ""))[:200]
                else:
                    reason = f"Router picked {picked.get('model')!r}, which isn't usable; "
            except (LLMError, ValueError) as exc:
                reason = f"Router model failed ({str(exc)[:80]}); "
        else:
            reason = f"Router model {ROUTER_MODEL} isn't usable; "
        if choice is None:
            choice, rule_reason = route_by_rules(query, usable_ids)
            reason, by = reason + "rules: " + rule_reason, "rules"
        chosen = by_id[choice]
        decision.update(by=by, reason=reason)
    decision.update(model=chosen["id"], name=chosen["name"], tier=chosen["tier"],
                    family=chosen["family"], seconds=round(time.time() - started, 4))
    return decision


def decision_for(model_id, reason, mode="auto", by="llm", router_model=None, seconds=0.0,
                 usage=None, cost=None):
    """A routing decision made elsewhere (e.g. by the orchestrator agent), in route()'s format."""
    model = {m["id"]: m for m in list_models()}.get(model_id)
    if not model:
        raise LLMError(f"Unknown model {model_id!r}.")
    if not model["available"]:
        raise LLMError(f"{model['name']} is not usable: {model['why']}.")
    return {"mode": mode, "by": by, "reason": reason, "router_model": router_model,
            "model": model["id"], "name": model["name"], "tier": model["tier"],
            "family": model["family"], "seconds": round(seconds, 4), "usage": usage, "cost": cost}
