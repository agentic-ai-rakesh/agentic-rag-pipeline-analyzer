"""
Eval agent: rechecks every product the search agents returned before the shopper sees
it, so only products that truly fit are shown (accuracy over recall).

For each product it checks:
    limits   price within the filters and the request's limits, in stock if asked
             (always by code: exact, never left to a model)
    fit      it is the kind of product asked for. With an LLM allowed, a lite model judges
             all of them in one call (prompts/eval_prompt.py); otherwise, or if
             that call fails, rules: its type is one of the request's target types (from
             the orchestrator), or, with no types, it is close in meaning to the request.
Then it keeps the consensus products that pass, lists what it removed and why, and
scores each search agent: precision = its products that passed / its products.
"""

import os
import time

import model_router
from model_router import chat_model, parse_json
from product_search.agents import catalog
from product_search.prompts.eval_prompt import EVAL_PROMPT

NAME = "eval_agent"
TITLE = "🧪 Eval agent"
EVAL_MODEL = os.getenv("PRODUCT_EVAL_MODEL", model_router.ROUTER_MODEL)


def _limits_ok(product, plan):
    filters, limits = plan["filters"], plan.get("constraints") or {}
    if filters.get("min_price") is not None and product["price"] < filters["min_price"]:
        return False, f"below the minimum price (${filters['min_price']:.0f})"
    if filters.get("max_price") is not None and product["price"] > filters["max_price"]:
        return False, f"over the price limit (${filters['max_price']:.0f})"
    if limits.get("in_stock") and product["stock"] <= 0:
        return False, "out of stock"
    return True, ""


def _line(p):
    stock = "out of stock" if p["stock"] == 0 else f"stock {p['stock']}"
    return (f"{p['product_id']} | {p['title']} | {p['item_type']} | {p['category']} | "
            f"${p['price']:.2f} | {p['rating']} | {stock}")


def run(state):
    """LangGraph node."""
    started = time.time()
    request, plan = state["request"], state["plan"]
    products = {}
    for run_ in state.get("results", []):
        for item in run_["results"]:
            products[item["product"]["product_id"]] = item["product"]
    verdicts, method, cost = {}, "rules", None

    # Fit: an LLM judge when allowed (one call for every product), else rules.
    if products and request.get("allow_llm") and EVAL_MODEL in {m["id"] for m in model_router.list_models()
                                                                  if m["available"]}:
        try:
            reply = (EVAL_PROMPT | chat_model(EVAL_MODEL, max_tokens=900)).invoke({
                "question": request["query"], "item_types": ", ".join(plan.get("item_types") or []) or "any",
                "constraints": plan.get("constraints") or "none",
                "products": "\n".join(_line(p) for p in products.values())})
            for v in parse_json(reply.content).get("verdicts", []):
                if isinstance(v, dict) and v.get("id") in products:
                    verdicts[v["id"]] = (bool(v.get("fits")), str(v.get("why", ""))[:120])
            if verdicts:
                method, cost = reply.response_metadata["name"], reply.response_metadata.get("cost")
        except Exception:
            verdicts = {}
    if len(verdicts) < len(products):  # rules for anything the judge didn't cover
        types = set(plan.get("item_types") or [])
        close = {} if types else catalog.similarity(plan.get("search_query") or request["query"],
                                                    list(products.values()))
        for pid, p in products.items():
            if pid in verdicts:
                continue
            if types:
                verdicts[pid] = (p["item_type"] in types, f"it is {p['item_type'].lower()}, not "
                                 + " / ".join(t.lower() for t in sorted(types)) if p["item_type"] not in types else "")
            else:
                verdicts[pid] = (close.get(pid, 0) >= catalog.RELEVANT_MIN, "not close to the request")

    # Limits: always by code.
    passed, removed = set(), []
    for pid, p in products.items():
        fits, why = verdicts.get(pid, (False, "not checked"))
        ok, limit_why = _limits_ok(p, plan)
        if fits and ok:
            passed.add(pid)
        else:
            removed.append({"id": pid, "title": p["title"], "why": limit_why or why or "doesn't fit the request"})

    per_agent = {}
    for run_ in state.get("results", []):
        ids = [i["product"]["product_id"] for i in run_["results"]]
        good = sum(pid in passed for pid in ids)
        per_agent[run_["technique"]] = {"returned": len(ids), "relevant": good,
                                        "precision": round(good / len(ids), 2) if ids else None}
    consensus = state.get("consensus") or {"results": []}
    kept = [c for c in consensus["results"] if c["product"]["product_id"] in passed][:request["top_k"]]
    ended = time.time()
    evaluation = {"method": method, "checked": len(products), "passed": len(passed),
                  "removed": removed, "per_agent": per_agent, "cost": cost,
                  "accuracy": round(len(passed) / len(products), 2) if products else None}
    return {"consensus": {**consensus, "results": kept, "before_eval": len(consensus["results"])},
            "evaluation": evaluation,
            "trace": [{"agent": NAME, "action": f"checked ({method})",
                       "detail": f"{len(passed)} of {len(products)} fit",
                       "started": round(started - state["started"], 3),
                       "ended": round(ended - state["started"], 3), "seconds": round(ended - started, 3)}]}
