"""
What the two RAG agents share: run the RAG pipeline (chat/ask.py) with the agent's
own answer prompt, guarded by a timeout, and turn failures into an `error` the
fallback agent can explain.
"""

import contextvars
import logging
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from rag_pipeline import analyzer
from rag_pipeline.chat import ask as rag_ask
from rag_pipeline.chat.agents.pipelines import SESSION
from utils.redact import redact_secrets

AGENT_TIMEOUT_SECONDS = float(os.getenv("AGENT_TIMEOUT_SECONDS", "240"))
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-agent")
log = logging.getLogger("agent")
def run_rag(state, agent_name, answer_prompt):
    """A LangGraph node body: {result} on success, {error} on failure, plus a trace entry."""
    request, route = state["request"], state["route"]
    kwargs = {"query": request["query"], "top_k": request.get("top_k"), "llm": request.get("llm", False),
              "model": request.get("model"), "cache": request.get("cache"),
              "cache_threshold": request.get("cache_threshold"),
              "query_rewrite": request.get("query_rewrite") or "off",
              "answer_prompt": answer_prompt, "decision": route.get("decision"), "agent": agent_name}
    if route["pipeline"] == SESSION:
        kwargs["session_id"] = request.get("session_id")
    else:
        kwargs["pipeline"] = route["pipeline"]
    started = time.perf_counter()

    def trace(action, detail):
        return [{"agent": agent_name, "action": action, "detail": detail,
                 "seconds": round(time.perf_counter() - started, 4), "cost": None}]

    # copy_context: the rag_ask trace nests under this agent's LangSmith run.
    future = _executor.submit(contextvars.copy_context().run, rag_ask.ask, **kwargs)
    try:
        result = future.result(timeout=AGENT_TIMEOUT_SECONDS)
    except FutureTimeout:
        return {"error": {"kind": "timeout", "agent": agent_name,
                          "message": f"No answer after {AGENT_TIMEOUT_SECONDS:.0f} s."},
                "trace": trace("stopped", f"timed out after {AGENT_TIMEOUT_SECONDS:.0f} s")}
    except analyzer.FlowError as exc:
        return {"error": {"kind": "pipeline_error", "agent": agent_name, "message": redact_secrets(exc)},
                "trace": trace("failed", redact_secrets(exc)[:120])}
    except Exception as exc:  # any bug or outage: the fallback agent explains it
        log.error("%s failed:\n%s", agent_name, traceback.format_exc())
        return {"error": {"kind": "agent_error", "agent": agent_name,
                          "message": f"{type(exc).__name__}: {redact_secrets(exc)[:300]}"},
                "trace": trace("failed", f"{type(exc).__name__}: {redact_secrets(exc)[:100]}")}
    found = len(result["results"])
    llm = result.get("llm") or {}
    detail = (f"{found} chunk{'s' * (found != 1)}"
              + (f" · answered by {llm['name']}" if llm.get("name") else "")
              + (" · from cache" if (result.get("cache") or {}).get("hit") else ""))
    return {"result": result, "trace": trace("answered" if found else "found nothing", detail)}
