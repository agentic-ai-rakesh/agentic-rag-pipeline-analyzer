"""
Orchestrator agent: the main agent. Every message from the Query/Prompt page (POST
/rag/ask) comes here first. It decides who handles it and with what, then runs the
LangGraph workflow:

    START → orchestrator ─┬─ smalltalk ─────────────────────────────→ END (its own reply)
                          ├─ URL or attached file → ingestion_agent ─┬─ added ──────→ END
                          │                           failed → fallback ┤
                          │          and a question was asked → orchestrator (again, on the
                          │                                    new pipeline) → RAG agent
                          ├─ docs pipeline → docs_rag_agent ─┬─ ok ──→ END
                          ├─ url pipeline  → urls_rag_agent ─┤
                          │                                  └─ no chunks / blocked /
                          │                                     LLM error / timeout /
                          │                                     crash → fallback_agent → END
                          └─ orchestrator failed ───────────────────→ fallback_agent → END

What it decides (prompts/orchestrator_prompt.py):
    intent    rag, or smalltalk (greetings, thanks, "how do I use this")
    pipeline  when the user picked 🧭 Auto: the index most likely to hold the answer
    agent     from the pipeline's kind: files → docs_rag_agent, web pages → urls_rag_agent
              (mixed → docs_rag_agent)
    model     in 🤖 Auto model routing: the cheapest model that can answer well. This
              replaces the separate router call, so auto routing still costs one call.

One LLM call (ORCHESTRATOR_MODEL, a lite model) makes these decisions, and only when
there is something to decide with an LLM: "Ask query with LLM" and an Auto choice.
Otherwise rules decide, for free: greetings by pattern, the pipeline by the question's
words found in each index, the model by model_router.route's rules.
"""

import logging
import operator
import os
import re
import time
import traceback
from typing import Annotated, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

import model_router
from rag_pipeline.chat.agents import docs_rag_agent, fallback_agent, ingestion_agent, pipelines, urls_rag_agent
from model_router import chat_model, parse_json
from utils.redact import redact_secrets
from rag_pipeline.chat.prompts.orchestrator_prompt import ORCHESTRATOR_PROMPT, model_task, pipeline_task

NAME = "orchestrator_agent"
TITLE = "🧭 Orchestrator"
ORCHESTRATOR_MODEL = os.getenv("ORCHESTRATOR_MODEL", model_router.ROUTER_MODEL)
AGENTS = {docs_rag_agent.NAME: docs_rag_agent, urls_rag_agent.NAME: urls_rag_agent,
          ingestion_agent.NAME: ingestion_agent, fallback_agent.NAME: fallback_agent}
SMALLTALK = re.compile(r"^\s*(hi+|hello|hey|hiya|good (morning|afternoon|evening)|thanks?( you)?|"
                       r"thank you( so much)?|ok(ay)?|cool|great|bye|who are you|what can you do|"
                       r"how (do|can) i use (this|you)|help)\b[\s!.?]*$", re.I)
log = logging.getLogger("agent")


class AgentState(TypedDict, total=False):
    request: dict             # the user's message and settings (POST /rag/ask)
    route: dict               # the orchestrator's decision
    result: Optional[dict]    # the RAG agent's answer (chat/ask.py format)
    error: Optional[dict]     # {kind, agent, message} when something failed
    fallback: Optional[dict]  # the fallback agent's reply
    ingest: Optional[dict]    # the ingestion agent's report
    trace: Annotated[list, operator.add]  # who did what, in order (each node appends)


# ---------------------------------------------------------------- the orchestrator node


def _agent_for(kind):
    return urls_rag_agent.NAME if kind == "urls" else docs_rag_agent.NAME


def _rules_pipeline(question, candidates, session_id):
    """The pipeline whose chunks share the most (rare) words with the question."""
    scored = [(pipelines.match_score(question, p["name"], session_id), i, p)
              for i, p in enumerate(candidates)]
    best = max(scored, key=lambda s: (s[0], -s[1]))
    return best[2], (f"most of the question's words are in {best[2]['name']}" if best[0]
                     else f"no index shares the question's words, so the first one ({best[2]['name']})")


def orchestrate(state):
    started = time.perf_counter()
    request = state["request"]
    ingest = state.get("ingest")
    # A URL or an attached file: the ingestion agent adds it first (once per message).
    if not ingest and (request.get("upload") or ingestion_agent.find_url(request["query"])):
        follow_up = None if request.get("upload") and not request["query"].strip() else \
            ingestion_agent.follow_up_question(request["query"])
        what = (f"file {request['upload']['filename']}" if request.get("upload")
                else ingestion_agent.find_url(request["query"]))
        route = {"intent": "ingest", "agent": ingestion_agent.NAME, "follow_up": follow_up,
                 "pipeline": None, "kind": None, "reason": f"the message adds {what}"
                 + (f" and asks “{follow_up}”" if follow_up else ""), "decided_by": "rules"}
        return {"route": route, "trace": [{"agent": NAME, "action": "routed (rules)",
                                           "detail": f"→ {ingestion_agent.TITLE} · {what}"[:120],
                                           "seconds": round(time.perf_counter() - started, 4), "cost": None}]}
    if ingest and state["route"].get("follow_up"):  # the question asked with the new document
        request = {**request, "message": request["query"], "query": state["route"]["follow_up"],
                   "pipeline": ingest["pipeline"]}
    question, session_id = request["query"], request.get("session_id")
    candidates = pipelines.available(session_id)
    if not candidates:
        return {"error": {"kind": "pipeline_error", "agent": NAME,
                          "message": "No pipeline yet: run all 7 stages on the RAG Pipeline Analyzer page."},
                "route": {}, "trace": [{"agent": NAME, "action": "no pipeline", "detail": "",
                                        "seconds": 0.0, "cost": None}]}
    by_name = {p["name"]: p for p in candidates}
    wanted = request.get("pipeline") or (pipelines.SESSION if session_id else pipelines.AUTO)
    if wanted != pipelines.AUTO and wanted not in by_name:
        return {"error": {"kind": "pipeline_error", "agent": NAME, "message": f"No pipeline named {wanted!r}."},
                "route": {}, "trace": [{"agent": NAME, "action": "unknown pipeline", "detail": wanted,
                                        "seconds": 0.0, "cost": None}]}
    chosen = by_name.get(wanted)
    with_llm = bool(request.get("llm"))
    auto_model = with_llm and (request.get("model") or model_router.AUTO) == model_router.AUTO
    models = [m for m in model_router.list_models() if m["available"]]

    intent, reply, pipeline, model_id, reason, by, cost, usage = "rag", "", chosen, None, "", "rules", None, None
    if with_llm and (chosen is None or auto_model) and ORCHESTRATOR_MODEL in {m["id"] for m in models}:
        try:  # one LLM call decides intent, pipeline and model
            message = (ORCHESTRATOR_PROMPT | chat_model(ORCHESTRATOR_MODEL, max_tokens=250)).invoke({
                "question": question,
                "pipeline_task": pipeline_task(candidates, chosen),
                "model_task": model_task(models, None if auto_model else
                                         (request.get("model") or "chosen by the user")),
            })
            data = parse_json(message.content)
            meta = message.response_metadata
            cost, usage, by = meta.get("cost"), meta.get("usage"), ORCHESTRATOR_MODEL
            intent = "smalltalk" if data.get("intent") == "smalltalk" else "rag"
            reply = str(data.get("reply") or "")[:500]
            reason = str(data.get("reason") or "")[:300]
            if chosen is None and data.get("pipeline") in by_name:
                pipeline = by_name[data["pipeline"]]
            if auto_model and data.get("model") in {m["id"] for m in models}:
                model_id = data["model"]
        except Exception as exc:  # rules take over below
            log.warning("orchestrator LLM failed: %s", exc)
            reason, by = f"the orchestrator model failed ({str(exc)[:80]}), so rules decided", "rules"
    if by == "rules" and SMALLTALK.match(question):
        intent, reply = "smalltalk", ("Hello! Ask me anything about your documents or pages, "
                                      "for example “what is his total experience?”.")
    if pipeline is None:  # rules: the index sharing the most words with the question
        pipeline, why = _rules_pipeline(question, candidates, session_id)
        reason = (reason + "; " if reason else "") + f"pipeline by rules: {why}"
    decision = None
    if intent == "rag" and auto_model:
        if model_id is None:  # rules, as model_router.route does without its LLM
            model_id, rule_reason = model_router.route_by_rules(question, {m["id"] for m in models})
            reason = (reason + "; " if reason else "") + f"model by rules: {rule_reason}"
        decision = model_router.decision_for(
            model_id, reason or "chosen by the orchestrator", mode="auto", by="orchestrator",
            router_model=ORCHESTRATOR_MODEL if by != "rules" else "rules",
            seconds=time.perf_counter() - started, usage=usage, cost=cost)
    agent = _agent_for(pipeline["kind"]) if intent == "rag" else None
    route = {"intent": intent, "reply": reply, "pipeline": pipeline["name"], "kind": pipeline["kind"],
             "pipeline_chosen_by": "user" if chosen else ("orchestrator" if by != "rules" else "rules"),
             "agent": agent, "model": decision["model"] if decision else request.get("model"),
             "decision": decision, "reason": reason, "decided_by": by, "cost": cost}
    detail = ("smalltalk: replied directly" if intent == "smalltalk"
              else f"→ {AGENTS[agent].TITLE} · {pipeline['name']}"
              + (f" · model {decision['model']}" if decision else ""))
    return {"route": route, "request": request,
            "trace": [{"agent": NAME, "action": f"routed ({by})", "detail": detail,
                       "seconds": round(time.perf_counter() - started, 4), "cost": cost}]}


def safe_orchestrate(state):
    try:
        return orchestrate(state)
    except Exception as exc:
        log.error("orchestrator failed:\n%s", traceback.format_exc())
        return {"route": {}, "error": {"kind": "agent_error", "agent": NAME,
                                       "message": f"{type(exc).__name__}: {redact_secrets(exc)[:300]}"},
                "trace": [{"agent": NAME, "action": "failed", "detail": redact_secrets(exc)[:120],
                           "seconds": 0.0, "cost": None}]}


# ---------------------------------------------------------------- the graph


def _after_orchestrator(state):
    if state.get("error"):
        return fallback_agent.NAME
    route = state["route"]
    return END if route["intent"] == "smalltalk" else route["agent"]


def _after_ingestion(state):
    if state.get("error"):
        return fallback_agent.NAME
    return NAME if state["route"].get("follow_up") else END


def _after_rag(state):
    return fallback_agent.NAME if fallback_agent.needs_fallback(state) else END


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node(NAME, safe_orchestrate)
    graph.add_node(docs_rag_agent.NAME, docs_rag_agent.run)
    graph.add_node(urls_rag_agent.NAME, urls_rag_agent.run)
    graph.add_node(ingestion_agent.NAME, ingestion_agent.run)
    graph.add_node(fallback_agent.NAME, fallback_agent.run)
    graph.add_edge(START, NAME)
    graph.add_conditional_edges(NAME, _after_orchestrator, {
        docs_rag_agent.NAME: docs_rag_agent.NAME, urls_rag_agent.NAME: urls_rag_agent.NAME,
        ingestion_agent.NAME: ingestion_agent.NAME, fallback_agent.NAME: fallback_agent.NAME, END: END})
    graph.add_conditional_edges(ingestion_agent.NAME, _after_ingestion,
                                {NAME: NAME, fallback_agent.NAME: fallback_agent.NAME, END: END})
    for rag_agent in (docs_rag_agent.NAME, urls_rag_agent.NAME):
        graph.add_conditional_edges(rag_agent, _after_rag,
                                    {fallback_agent.NAME: fallback_agent.NAME, END: END})
    graph.add_edge(fallback_agent.NAME, END)
    return graph.compile()


GRAPH = build_graph()


# ---------------------------------------------------------------- running it


def _empty_answer(query, message):
    """The answer format the page and the chat history expect, when no agent produced one."""
    return {"query": query, "retriever_query": {}, "requery": None, "reranker": None, "results": [],
            "search_mode": None, "guardrails": {}, "suggestions": {}, "message": message,
            "step_timings": [], "llm": None, "query_rewrite": None, "pipeline": None,
            "settings": None, "processing_seconds": 0.0, "load_seconds": 0.0, "load_steps": [],
            "cache": None}


def run(request):
    """
    Handle one message. `request` has the POST /rag/ask fields (query, pipeline or
    session_id, top_k, llm, model, cache, cache_threshold, query_rewrite). Returns the
    usual answer plus `agent`: {route, trace, fallback, reply, cost}.
    """
    started = time.perf_counter()
    state = {"request": request, "trace": []}
    try:
        # One LangSmith trace per message (when tracing is on); the agents are its children.
        final = GRAPH.invoke(state, config={
            "run_name": "query_prompt", "tags": ["query_prompt"],
            "metadata": {"pipeline": request.get("pipeline"), "llm": bool(request.get("llm")),
                         "model": request.get("model"), "retry": bool(request.get("retry")),
                         "attachment": (request.get("upload") or {}).get("filename")}})
    except Exception as exc:  # even the graph failing gets a polite reply
        log.error("agent graph failed:\n%s", traceback.format_exc())
        final = {**state, "route": {}, "error": {"kind": "agent_error", "agent": "graph",
                                                 "message": f"{type(exc).__name__}: {redact_secrets(exc)[:300]}"}}
        final.update(fallback_agent.run(final))
        final["trace"] = state["trace"] + final["trace"]
    route = final.get("route") or {}
    fallback = final.get("fallback")
    ingest = final.get("ingest")
    answer = final.get("result") or _empty_answer(
        request["query"], fallback["message"] if fallback else
        (ingest or {}).get("message") or route.get("reply", ""))
    trace = final.get("trace", [])
    # The agents' own steps join the pipeline's steps in Time per step.
    head = [{"name": t["agent"], "title": AGENTS[t["agent"]].TITLE if t["agent"] in AGENTS else TITLE,
             "detail": t["detail"], "seconds": t["seconds"]}
            for t in trace if t["agent"] in (NAME, ingestion_agent.NAME)]
    tail = [{"name": t["agent"], "title": fallback_agent.TITLE, "detail": f"{t['action']} · {t['detail']}",
             "seconds": t["seconds"]} for t in trace if t["agent"] == fallback_agent.NAME]
    answer["step_timings"] = head + list(answer.get("step_timings") or []) + tail
    # Processing includes the agents' own time (routing, fallback reply), not only the search.
    if final.get("result"):
        answer["processing_seconds"] = round(answer["processing_seconds"]
                                             + sum(t["seconds"] for t in head + tail), 3)
    else:
        answer["processing_seconds"] = round(time.perf_counter() - started, 3)
    # The orchestrator's LLM cost is already inside the answer's LLM cost when it picked the
    # model and that model answered fresh; otherwise it is counted here, with the fallback's.
    llm_answered = bool((answer.get("llm") or {}).get("name")) and not (answer.get("cache") or {}).get("hit")
    orchestrator_cost = route.get("cost") if route.get("decided_by") not in (None, "rules") else None
    if route.get("decision") and llm_answered:
        orchestrator_cost = None
    costs = [c for c in (orchestrator_cost, (fallback or {}).get("cost"), (ingest or {}).get("cost")) if c]
    answer["agent"] = {
        "route": {k: v for k, v in route.items() if k != "decision"},
        "agent_title": AGENTS[route["agent"]].TITLE if route.get("agent") in AGENTS else None,
        "reply": route.get("reply") if route.get("intent") == "smalltalk" else None,
        "fallback": fallback, "error": final.get("error"), "trace": trace, "ingest": ingest,
        # The question asked together with a new document, as it was searched.
        "question": (final.get("request") or {}).get("query")
                    if ingest and (final.get("request") or {}).get("message") else None,
        "cost": round(sum(costs), 6) if costs else None,
    }
    return answer
