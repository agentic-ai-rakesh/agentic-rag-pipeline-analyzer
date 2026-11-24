"""
Product search orchestrator: the main agent of the Product page. Every search request
comes here first (POST /products/agents). It understands the request, plans which
search agents run and how, then runs them as a LangGraph workflow:

    START → 🧭 orchestrator ─┬─ ⚡ parallel:   Send → [keyword, bm25, semantic, hybrid, llm] at once ─┐
                             ├─ ➡️ sequential: keyword → bm25 → semantic → hybrid → llm ───────────────┼→ 🤝 consensus
                             ├─ one technique (or 🧭 Auto's pick): that agent only ───────────────────┘      │
                             └─ not a product request (smalltalk, off-topic, not sold) → 🛟 fallback      🧪 eval
                                                                     nothing fits after the eval → 🛟 fallback → END

What the orchestrator does:
    understand   reads hard limits from the request ("under $40", "between 20 and 40",
                 "in stock"), applies them as filters for every agent, and gives the
                 keyword and meaning agents the request without them ("comfy sneakers for
                 jogging under $100" → "comfy sneakers for jogging" + max $100), so a
                 number can't match unrelated products; the LLM agent gets it whole
    plan         compare: all five agents (four without the LLM); one technique: that
                 agent; 🧭 auto: the best agent for the request, chosen by a lite LLM
                 (prompts/orchestrator_prompt.py) or, without an LLM, by rules
    execute      parallel (all at once, LangGraph Send) or sequential (one after another),
                 so the two can be timed against each other
Each agent records its start and end, so the page can draw the timeline and compute
the speed-up (sum of agent times / wall time).
"""

import operator
import os
import re
import time
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

import model_router
from model_router import chat_model, parse_json
from product_search.agents import (bm25_agent, catalog, consensus_agent, eval_agent, fallback_agent, hybrid_agent,
                           keyword_agent, llm_agent, semantic_agent)
from product_search.agents.common import search_techniques
from product_search.prompts.orchestrator_prompt import ORCHESTRATOR_PROMPT

NAME = "product_orchestrator_agent"
TITLE = "🧭 Product orchestrator"
SEARCH_AGENTS = {a.TECHNIQUE: a for a in (keyword_agent, bm25_agent, semantic_agent, hybrid_agent, llm_agent)}
ORDER = ["keyword", "bm25", "semantic", "hybrid", "llm"]
ROUTER_MODEL = os.getenv("PRODUCT_ORCHESTRATOR_MODEL", model_router.ROUTER_MODEL)
# The phrases that state limits, removed from the request the keyword/meaning agents search.
_LIMITS = re.compile(r"\b(?:between\s+\$?\s*\d+(?:\.\d+)?\s*(?:and|-|to)\s*\$?\s*\d+(?:\.\d+)?|"
                     r"(?:under|below|less than|cheaper than|up to|max(?:imum)?|within|over|above|"
                     r"more than|at least|min(?:imum)?)\s*\$?\s*\d+(?:\.\d+)?|in stock|in-stock|available)"
                     r"(?:\s*(?:dollars|usd|\$))?", re.I)


class ProductState(TypedDict, total=False):
    request: dict
    started: float
    plan: dict
    results: Annotated[list, operator.add]   # one entry per search agent (in any order)
    consensus: Optional[dict]
    evaluation: Optional[dict]               # the eval agent's check of every product
    fallback: Optional[dict]
    trace: Annotated[list, operator.add]


# ---------------------------------------------------------------- the orchestrator node


def _rules_agent(query, constraints, allow_llm):
    """🧭 Auto without an LLM: the agent that usually fits this kind of request."""
    words = re.findall(r"[a-z0-9]+", query.lower())
    brands = {p["brand"].lower() for p in search_techniques._catalog_index()["products"]}
    if constraints or len(words) >= 6:
        return ("llm", "the request has limits or several conditions") if allow_llm else \
               ("semantic", "a described need, matched by meaning")
    if brands & set(words):
        return "keyword", "it names a brand: exact words fit best"
    if len(words) <= 1:
        return "bm25", "a single keyword"
    return "hybrid", "a short request: keywords and meaning together"


SMALLTALK = re.compile(r"^\s*(hi+|hello|hey|thanks?( you)?|thank you|good (morning|afternoon|evening)|"
                       r"bye|ok(ay)?|help|how (do|does) (this|it) work|what can you do)\b[\s!.?]*$", re.I)
QUESTION = re.compile(r"^\s*(what|who|why|when|where|which|how|tell|explain|is|are|can|could|do|does|"
                      r"should|write|translate|calculate)\b", re.I)
INTENTS = ("product", "unavailable", "smalltalk", "off_topic")


def _understand_rules(query, search_query):
    """Without an LLM: smalltalk by pattern; otherwise the product types the request matches."""
    if SMALLTALK.match(query):
        return {"intent": "smalltalk", "item_types": [], "reply": "", "reason": "a greeting"}
    types, scored = catalog.target_types(search_query)
    if types:
        return {"intent": "product", "item_types": types, "reply": "",
                "reason": f"matches {', '.join(types)} ({scored[0][0]:.2f})"}
    intent = "off_topic" if QUESTION.match(query) else "unavailable"
    return {"intent": intent, "item_types": [t for _, t in scored[:2]] if intent == "unavailable" else [],
            "reply": "", "reason": f"closest type {scored[0][1]} only {scored[0][0]:.2f} (< {catalog.MATCH_MIN})"}


def _check_named(understanding, search_query):
    """
    A request that names a store brand or a product type's full name is a product request,
    whatever the LLM (or the meaning rules) decided: an LLM that doesn't know a brand such
    as "TechNova" may call it "unavailable". The named types are always targeted.
    """
    names = catalog.named(search_query)
    if not (names["brands"] or names["types"]):
        return understanding
    if understanding["intent"] == "product":
        extra = [t for t in names["types"] if t not in understanding["item_types"]]
        return {**understanding, "item_types": understanding["item_types"] + extra}
    if understanding["intent"] == "smalltalk":
        return understanding
    types = names["types"]
    if not types:  # a brand alone: its types that fit the request's meaning, else all of them
        fitting = [t for t in catalog.target_types(search_query)[0] if t in names["brand_types"]]
        types = fitting or names["brand_types"]
    said = understanding["intent"].replace("_", "-")
    named = ", ".join([b.title() for b in names["brands"]] + names["types"])
    return {"intent": "product", "item_types": types, "reply": "",
            "reason": f"names {named}, which the store sells (first read as {said})"}


def orchestrate(state):
    started = time.time()
    request = state["request"]
    query = request["query"]
    constraints = search_techniques.parse_constraints(query)
    filters = search_techniques._merge(
        {"min_price": request.get("min_price"), "max_price": request.get("max_price"),
         "category": request.get("category")}, constraints)
    search_query = " ".join(_LIMITS.sub(" ", query).split()) or query
    allow_llm = bool(request.get("allow_llm"))
    mode = request.get("mode") or "compare"
    decided_by, cost, agent_pick = "rules", None, None

    # 1. Understand: is it a product request, and for which product types?
    understanding = None
    usable = {m["id"] for m in model_router.list_models() if m["available"]}
    if allow_llm and ROUTER_MODEL in usable:
        try:
            reply = (ORCHESTRATOR_PROMPT | chat_model(ROUTER_MODEL, max_tokens=250)).invoke({
                "catalog": catalog.summary(), "brands": catalog.brands_summary(),
                "question": query, "constraints": constraints or "none",
                "agent_task": ("Choose the agent (\"agent\")." if mode == "auto" else "Leave \"agent\" empty.")})
            data = parse_json(reply.content)
            if data.get("intent") in INTENTS:
                known = set(catalog.index()["types"])
                understanding = {"intent": data["intent"],
                                 "item_types": [t for t in data.get("item_types", []) if t in known],
                                 "reply": str(data.get("reply") or "")[:300],
                                 "reason": str(data.get("reason") or "")[:200]}
                agent_pick = data.get("agent") if data.get("agent") in SEARCH_AGENTS else None
                decided_by, cost = reply.response_metadata["name"], reply.response_metadata.get("cost")
        except Exception as exc:
            understanding = None
            decided_by = f"rules (the router failed: {str(exc)[:60]})"
    if understanding is None:
        understanding = _understand_rules(query, search_query)
    understanding = _check_named(understanding, search_query)
    if understanding["intent"] == "product" and not understanding["item_types"]:
        understanding["item_types"] = catalog.target_types(search_query)[0]

    # 2. Plan: which search agents run (none when it isn't a product request).
    reason = understanding["reason"]
    if understanding["intent"] != "product":
        agents = []
    elif mode == "compare":
        agents = [t for t in ORDER if allow_llm or t != "llm"]
    elif mode == "auto":
        if agent_pick == "llm" and not allow_llm:
            agent_pick = None
        if agent_pick is None:
            agent_pick, why = _rules_agent(search_query, constraints, allow_llm)
            reason = f"{reason}; {why}" if reason else why
        agents = [agent_pick]
    elif mode in SEARCH_AGENTS:
        agents = [mode]
    else:
        raise ValueError(f"mode must be compare, auto or one of: {', '.join(SEARCH_AGENTS)}")
    execution = request.get("execution", "parallel") if len(agents) > 1 else ("single" if agents else "none")
    plan = {"mode": mode, "agents": agents, "execution": execution, "reason": reason,
            "decided_by": decided_by, "constraints": constraints, "filters": filters,
            "search_query": search_query, "cost": cost, **understanding}
    ended = time.time()
    detail = (f"{understanding['intent']}: {', '.join(understanding['item_types']) or '—'} → "
              + (f"{execution}: {', '.join(agents)}" if agents else "fallback"))
    return {"plan": plan,
            "trace": [{"agent": NAME, "action": f"understood ({decided_by})", "detail": detail,
                       "started": round(started - state["started"], 3),
                       "ended": round(ended - state["started"], 3), "seconds": round(ended - started, 3)}]}


# ---------------------------------------------------------------- routing between nodes


def _dispatch(state):
    """After the orchestrator: every agent at once (Send), or the first one."""
    plan = state["plan"]
    if not plan["agents"]:  # not a product request: the fallback agent answers
        return fallback_agent.NAME
    names = [SEARCH_AGENTS[t].NAME for t in plan["agents"]]
    if plan["execution"] == "parallel":
        return [Send(name, state) for name in names]
    return names[0]


def _next(state):
    """After a search agent: in sequence, the next one; otherwise the consensus."""
    plan = state["plan"]
    if plan["execution"] == "parallel":
        return consensus_agent.NAME
    done = len(state.get("results", []))
    return SEARCH_AGENTS[plan["agents"][done]].NAME if done < len(plan["agents"]) else consensus_agent.NAME


def _after_eval(state):
    return fallback_agent.NAME if fallback_agent.needed(state) else END


def build_graph():
    graph = StateGraph(ProductState)
    graph.add_node(NAME, orchestrate)
    names = [a.NAME for a in SEARCH_AGENTS.values()]
    for agent in SEARCH_AGENTS.values():
        graph.add_node(agent.NAME, agent.run)
        graph.add_conditional_edges(agent.NAME, _next, names + [consensus_agent.NAME])
    graph.add_node(consensus_agent.NAME, consensus_agent.run)
    graph.add_node(eval_agent.NAME, eval_agent.run)
    graph.add_node(fallback_agent.NAME, fallback_agent.run)
    graph.add_edge(START, NAME)
    graph.add_conditional_edges(NAME, _dispatch, names + [fallback_agent.NAME])
    graph.add_edge(consensus_agent.NAME, eval_agent.NAME)
    graph.add_conditional_edges(eval_agent.NAME, _after_eval, [fallback_agent.NAME, END])
    graph.add_edge(fallback_agent.NAME, END)
    return graph.compile()


GRAPH = build_graph()


def run(request):
    """
    One product search. `request`: query, category, min_price, max_price, top_k, min_score,
    mode (compare, auto or a technique), execution (parallel or sequential), allow_llm, model.
    Returns {plan, agents (sorted by start), consensus, fallback, trace, timing}.
    """
    started = time.time()
    final = GRAPH.invoke({"request": request, "started": started, "results": [], "trace": []},
                         config={"run_name": "product_search", "tags": ["product_search"],
                                 "metadata": {"mode": request.get("mode"), "execution": request.get("execution")}})
    wall = time.time() - started
    agents = sorted(final.get("results", []), key=lambda r: r["started"])
    busy = sum(r["seconds"] for r in agents)
    llm_cost = (sum((r.get("llm") or {}).get("cost") or 0 for r in agents) + (final["plan"].get("cost") or 0)
                + ((final.get("evaluation") or {}).get("cost") or 0))
    return {"plan": final["plan"], "agents": agents, "consensus": final.get("consensus") or {"results": []},
            "evaluation": final.get("evaluation"),
            "fallback": final.get("fallback"), "trace": sorted(final.get("trace", []), key=lambda t: t["started"]),
            "timing": {"wall_seconds": round(wall, 3), "agents_seconds": round(busy, 3),
                       "speedup": round(busy / wall, 2) if wall else None,
                       "cost": round(llm_cost, 6) if llm_cost else None}}
