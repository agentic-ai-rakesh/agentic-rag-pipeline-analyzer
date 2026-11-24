"""
Consensus agent: the fan-in step. It waits for every search agent the orchestrator
started (in parallel or one after another), then merges their rankings into one list
with reciprocal rank fusion, and counts how many agents found each product. With one
agent, its list is the answer as it is.
"""

import time

NAME = "consensus_agent"
TITLE = "🤝 Consensus agent"
RRF_K = 60


def run(state):
    """LangGraph node."""
    started = time.time()
    runs = [r for r in state.get("results", []) if r["results"]]
    k = state["request"]["top_k"]
    scores, votes, products, reasons = {}, {}, {}, {}
    for run_ in runs:
        for rank, item in enumerate(run_["results"], 1):
            pid = item["product"]["product_id"]
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (RRF_K + rank)
            votes.setdefault(pid, []).append(run_["title"])
            products[pid] = item["product"]
            if item.get("reason"):
                reasons[pid] = item["reason"]
    # Up to 2k: the eval agent removes what doesn't fit and keeps the best k.
    order = sorted(scores, key=lambda pid: (-len(votes[pid]), -scores[pid]))[:2 * k]
    consensus = {"results": [{"score": round(scores[pid], 4), "product": products[pid],
                              "votes": votes[pid], "reason": reasons.get(pid, "")} for pid in order],
                 "agents": len(runs)}
    ended = time.time()
    return {"consensus": consensus,
            "trace": [{"agent": NAME, "action": "merged",
                       "detail": f"{len(order)} products from {len(runs)} agent(s)",
                       "started": round(started - state["started"], 3),
                       "ended": round(ended - state["started"], 3), "seconds": round(ended - started, 3)}]}
