"""
What the five product search agents share: run one technique from
product_search/search_techniques.py and report what it found, with its start and end
time (seconds from the request), so parallel and sequential runs can be compared.
"""

import time
import traceback

from product_search import search_techniques

TITLES = {"keyword": "🔤 Keyword agent", "bm25": "📊 BM25 agent", "semantic": "🧠 Semantic agent",
          "hybrid": "⚖️ Hybrid agent", "llm": "🤖 LLM search agent"}


def run_technique(state, technique):
    """A LangGraph node body for one search agent."""
    request, plan = state["request"], state["plan"]
    started = time.time()
    entry = {"agent": f"{technique}_agent", "technique": technique, "title": TITLES[technique],
             "started": round(started - state["started"], 3)}
    try:
        # The orchestrator's cleaned request (limits applied as filters); the LLM reads it whole.
        query = request["query"] if technique == "llm" else plan.get("search_query") or request["query"]
        out = search_techniques.run(technique, query, plan["filters"], k=request["top_k"],
                                    min_score=request["min_score"], model=request.get("model"))
        entry.update(results=[{"score": r["score"], "reason": r["reason"],
                               "product": {k: v for k, v in r["product"].items() if k != "tags"}}
                              for r in out["results"]],
                     candidates=out["candidates"], score_label=out["score_label"], llm=out["llm"],
                     error=None)
    except Exception as exc:  # one agent failing never stops the others
        entry.update(results=[], candidates=0, score_label="", llm=None,
                     error=f"{type(exc).__name__}: {str(exc)[:200]}")
        traceback.print_exc()
    ended = time.time()
    entry.update(ended=round(ended - state["started"], 3), seconds=round(ended - started, 3))
    return {"results": [entry],
            "trace": [{"agent": entry["agent"], "action": "searched",
                       "detail": f"{len(entry['results'])} found" + (f" · {entry['error']}" if entry["error"] else ""),
                       "started": entry["started"], "ended": entry["ended"], "seconds": entry["seconds"]}]}
