"""
Product fallback agent: answers whenever the shopper would otherwise get nothing useful,
politely, with what to do next. Rules only (instant, free); when the orchestrator's LLM
already wrote a reply for the message, it uses that reply.

    smalltalk     a greeting or thanks → a short welcome and what can be searched
    off_topic     not about shopping → what this search can help with
    unavailable   a product the store doesn't sell → say so, and the closest types we sell
    no_relevant   products were found but the eval agent rejected them all → why, and tips
    no_results    no agent found anything → tips (relax a limit, other words, another agent)
    error         the agents failed → try again
Every reply ends with example searches built from the store's own product types.
"""

import time

from product_search.agents import catalog

NAME = "product_fallback_agent"
TITLE = "🛟 Fallback agent"


def reason(state):
    """Why the fallback must answer, or None if the shopper has good results."""
    plan = state.get("plan") or {}
    if plan.get("intent", "product") != "product":
        return plan["intent"]
    runs = state.get("results", [])
    if runs and all(r.get("error") for r in runs):
        return "error"
    if (state.get("consensus") or {}).get("results"):
        return None
    return "no_relevant" if (state.get("evaluation") or {}).get("checked") else "no_results"


def _examples(types):
    return [f"“{t.lower()}”" for t in types[:3]]


def run(state):
    """LangGraph node."""
    started = time.time()
    why = reason(state) or "no_results"
    request, plan = state["request"], state.get("plan") or {}
    data = catalog.index()
    close = [t for _, t in catalog.match_types(plan.get("search_query") or request["query"])][:3]
    categories = ", ".join(data["by_category"])
    tips = []
    if why == "smalltalk":
        message = plan.get("reply") or "Hello! I can help you find products in our store."
        tips.append(f"We sell {categories}.")
    elif why == "off_topic":
        message = plan.get("reply") or "Sorry, I can only help you find products in our store."
        tips.append(f"Try searching for something in {categories}.")
    elif why == "unavailable":
        message = plan.get("reply") or "Sorry, we don't sell that."
        nearest = plan.get("item_types") or close
        if nearest:
            tips.append(f"The closest things we sell: {', '.join(nearest)}.")
    elif why == "no_relevant":
        evaluation = state.get("evaluation") or {}
        message = (f"Sorry, none of the {evaluation.get('checked', 0)} products the agents found "
                   "really fits this request, so I'm not showing them.")
        first = (evaluation.get("removed") or [{}])[0]
        if first.get("why"):
            tips.append(f"For example, {first['title']} was left out: {first['why']}.")
        if plan.get("constraints"):
            tips.append("Relax the limit in the request (price or stock), or widen the price filter.")
    elif why == "error":
        message = "Sorry, the search agents ran into a problem this time. Please try again."
        tips.append("If it keeps failing, check the API log.")
    else:  # no_results
        message = "Sorry, no product matches this request."
        if plan.get("constraints"):
            tips.append("Relax the limit in the request (price or stock), or widen the price filter.")
        if request.get("category"):
            tips.append("Search all categories instead of one.")
        if plan.get("agents") and not set(plan["agents"]) & {"semantic", "hybrid", "llm"}:
            tips.append("Try 🧠 Semantic or ⚖️ Hybrid: they match by meaning, not only exact words.")
    if why not in ("error",):
        tips.append("For example: " + ", ".join(_examples(close or data["types"])) + ".")
    ended = time.time()
    return {"fallback": {"reason": why, "message": message, "tips": tips[:3]},
            "trace": [{"agent": NAME, "action": f"answered ({why})", "detail": message[:80],
                       "started": round(started - state["started"], 3),
                       "ended": round(ended - state["started"], 3), "seconds": round(ended - started, 3)}]}


def needed(state):
    return reason(state) is not None
