"""
Fallback agent: takes over whenever the user would otherwise get no answer.

Task (DESCRIPTION below). It runs when:
    no_context      the retriever sent no chunks to the LLM (none passed the min score)
    blocked         the input guardrails blocked the question
    llm_error       chunks were found but every model failed to write the answer
    timeout         an agent took longer than AGENT_TIMEOUT_SECONDS
    agent_error     an agent or step crashed (a bug, MongoDB/Ollama/API outage, ...)
    pipeline_error  the pipeline couldn't be used (missing index, unfinished flow)

It works out the reason, then writes a polite reply: what happened, why, 2-3
rewritten questions with a better chance (shown as buttons), and 2-3 options in the
app. With "Ask query with LLM" a lite model writes it (prompts/fallback_prompt.py);
without an LLM, for blocked questions, or if that model fails too, rules write it.
"""

import os
import re
import time

import model_router
from rag_pipeline.chat.agents import pipelines
from rag_pipeline.utils.embd import tokenize
from model_router import chat_model, parse_json
from rag_pipeline.chat.prompts.fallback_prompt import FALLBACK_PROMPT, PROBLEMS

NAME = "fallback_agent"
TITLE = "🛟 Fallback agent"
DESCRIPTION = ("Take over when retrieval finds no chunks or any agent or step fails (LLM error, "
               "timeout, crash): understand the reason, explain it politely, and suggest rewritten "
               "questions and other options with a better chance of success.")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", model_router.ROUTER_MODEL)


def needs_fallback(state):
    """The reason the fallback agent must take over, or None if the answer is fine."""
    if state.get("error"):
        return state["error"]["kind"]
    result = state.get("result")
    if result is None:
        return "agent_error"
    if result["guardrails"].get("blocked"):
        return "blocked"
    if not result["results"]:
        return "no_context"
    llm = result.get("llm") or {}
    if llm.get("error"):
        return "llm_error"
    return None


def _options(reason, state, others):
    """Concrete things the user can do in this app, best first."""
    request = state["request"]
    opts = []
    if reason == "no_context":
        if (request.get("query_rewrite") or "off") == "off" and request.get("llm"):
            opts.append("Turn on ⚙️ Parameters → Understand query with LLM → “Only when search finds "
                        "nothing”, so abbreviations and typos are rewritten into the document's words.")
        opts.append("Use the document's own words: full terms instead of abbreviations, and fewer words.")
        if others:
            opts.append(f"Pick another pipeline in the left panel (for example {others[0]}), or 🧭 Auto.")
        opts.append("Raise Top K in ⚙️ Parameters, or lower the min score at the Retrieval stage "
                    "on the RAG Pipeline Analyzer page.")
    elif reason == "blocked":
        opts += ["Rephrase the question without the part the guardrails flagged.",
                 "Ask about the content of the documents (not instructions to the assistant)."]
    elif reason == "llm_error":
        opts += ["Pick another model, or 🤖 Auto model routing, in ⚙️ Parameters and ask again.",
                 "Choose “Ask without LLM” to see the retrieved chunks right away.",
                 "Try again in a minute: the model provider may be busy."]
    elif reason == "timeout":
        opts += ["Pick a lite model in ⚙️ Parameters (the local Llama model is slow on a CPU).",
                 "Choose “Ask without LLM” for the retrieved chunks only.",
                 "Ask again: the first question after a restart also loads the models."]
    elif reason == "ingest_error":
        opts += ["Check the link opens in a browser without a login, or try another page.",
                 "Download the page or file and attach it as a .pdf or .docx instead.",
                 "Use the RAG Pipeline Analyzer page to build it step by step."]
    else:  # agent_error, pipeline_error
        if others:
            opts.append(f"Pick another pipeline in the left panel (for example {others[0]}).")
        opts += ["Ask again: it may have been a passing problem.",
                 "If it keeps failing, restart the app (make run) and check the API log."]
    return opts[:3]


def _rule_reply(reason, state, missing, others):
    request = state["request"]
    question = request["query"]
    detail = (state.get("error") or {}).get("message", "")
    blocked = [c for c in ((state.get("result") or {}).get("guardrails") or {}).get("checks", [])
               if c.get("status") == "block"]
    messages = {
        "no_context": "Sorry, I couldn't find anything in the documents that matches this question "
                      "closely enough, so there's no answer this time."
                      + (f" The documents don't use the word{'s' * (len(missing) > 1)} "
                         f"{', '.join(missing)}." if missing else "")
                      + " Rewording it usually helps.",
        "blocked": "Sorry, I can't search for this question: the safety checks stopped it"
                   + (f" ({blocked[0]['check'].lower()})" if blocked else "") + ". Please rephrase it.",
        "llm_error": "Sorry, I found matching parts of the documents, but the language model "
                     "couldn't write the answer this time. Please try again or pick another model.",
        "timeout": "Sorry, this took longer than expected, so I stopped it. Please try again; "
                   "a lighter option usually finishes quickly.",
        "pipeline_error": "Sorry, I couldn't use the selected pipeline. Please pick another one.",
        "ingest_error": "Sorry, I couldn't add that document: it couldn't be read or processed.",
        "agent_error": "Sorry, something went wrong on my side while answering. Please try again.",
    }
    # Without an LLM only a safe rewrite is offered: the question without the words the
    # documents don't contain, when enough real words remain.
    suggestions = []
    if reason == "no_context" and missing:
        kept = [w for w in re.findall(r"\S+", question) if w.lower().strip("?.,!") not in missing]
        if len(tokenize(" ".join(kept))) >= 2:
            suggestions.append(" ".join(kept))
    return {"message": messages.get(reason, messages["agent_error"]),
            "reason": PROBLEMS.get(reason, PROBLEMS["agent_error"])
                      + (f" ({detail[:160]})" if detail and reason in ("agent_error", "pipeline_error",
                                                                       "ingest_error") else ""),
            "suggestions": suggestions[:3]}


def retry_plan(reason, state, suggestions):
    """
    The retry the fallback agent would try on its own idea: {query, changes, summary},
    or None when retrying can't help (blocked questions) or this already is a retry.
    It only runs if the user allows it (the page asks first).
    """
    request = state["request"]
    if request.get("retry") or reason in ("blocked", "ingest_error"):
        return None
    with_llm = bool(request.get("llm"))
    top_k = int(request.get("top_k") or 3)
    query, changes, said = request["query"], {}, []
    if reason == "no_context":
        if suggestions:
            query = suggestions[0]
            said.append(f"the question rewritten as “{query}”")
        if with_llm and (request.get("query_rewrite") or "off") == "off":
            changes["query_rewrite"] = "fallback"
            said.append("Understand query with LLM on")
        changes["top_k"] = min(top_k + 2, 10)
        said.append(f"Top K {changes['top_k']}")
        if request.get("pipeline") not in (None, pipelines.AUTO, pipelines.SESSION):
            changes["pipeline"] = pipelines.AUTO
            said.append("🧭 Auto pipeline (the orchestrator may pick another index)")
    elif reason == "llm_error":
        failed = (state.get("route") or {}).get("model") or request.get("model")
        usable = [m["id"] for m in model_router.list_models() if m["available"]]
        backup = next((m for m in ("gemini-lite", "chatgpt-lite", "claude-lite") if m in usable and m != failed), None)
        if not backup:
            return None
        changes["model"] = backup
        said.append(f"another model ({model_router.get_model(backup)['name']})")
    elif reason == "timeout":
        usable = [m["id"] for m in model_router.list_models() if m["available"]]
        fast = next((m for m in ("gemini-lite", "chatgpt-lite") if m in usable), None)
        if with_llm and fast:
            changes["model"] = fast
            said.append(f"a fast lite model ({model_router.get_model(fast)['name']})")
        changes["query_rewrite"] = "off"
        said.append("no extra LLM steps")
    else:  # agent_error, pipeline_error: a passing problem, or another index
        if request.get("pipeline") not in (None, pipelines.AUTO):
            changes["pipeline"] = pipelines.AUTO
            said.append("🧭 Auto pipeline")
        said.append("the same question once more")
    return {"query": query, "changes": changes,
            "summary": "Shall I try again with " + ", ".join(said) + "?"}


def run(state):
    """LangGraph node: explain the problem politely and suggest better options."""
    started = time.perf_counter()
    reason = needs_fallback(state) or "agent_error"
    request, route = state["request"], state.get("route") or {}
    pipeline = route.get("pipeline")
    session_id = request.get("session_id")
    try:
        missing = pipelines.missing_words(request["query"], pipeline, session_id) if pipeline else []
        topics = pipelines.topic_words(pipeline, session_id) if pipeline else []
        others = [p["name"] for p in pipelines.available(session_id) if p["name"] != pipeline]
    except Exception:  # the fallback must never fail itself
        missing, topics, others = [], [], []
    options = _options(reason, state, [o for o in others if o != pipelines.SESSION])
    reply, by, cost = None, "rules", None
    # The model writes it only when the user asked for an LLM; never for blocked questions.
    usable = {m["id"] for m in model_router.list_models() if m["available"]}
    if request.get("llm") and reason != "blocked" and FALLBACK_MODEL in usable:
        try:
            message = (FALLBACK_PROMPT | chat_model(FALLBACK_MODEL, max_tokens=400)).invoke({
                "question": request["query"], "problem": PROBLEMS.get(reason, PROBLEMS["agent_error"]),
                "details": (state.get("error") or {}).get("message", "") or "none",
                "missing_words": ", ".join(missing) or "none",
                "topic_words": ", ".join(topics) or "unknown",
                "pipeline_kind": route.get("kind", "unknown"),
                "available_options": "\n".join(f"- {o}" for o in options),
            })
            data = parse_json(message.content)
            if data.get("message"):
                reply = {"message": str(data["message"])[:600], "reason": str(data.get("reason", ""))[:300],
                         "suggestions": [str(s)[:200] for s in data.get("suggestions", [])][:3],
                         "options": [str(o)[:200] for o in data.get("options", [])][:3] or options}
                by, cost = message.response_metadata["name"], message.response_metadata.get("cost")
        except Exception:
            reply = None  # fall through to the rules
    if reply is None:
        reply = {**_rule_reply(reason, state, missing, others), "options": options}
    fallback = {"reason_code": reason, **reply, "written_by": by, "missing_words": missing,
                "retry": retry_plan(reason, state, reply.get("suggestions") or []),
                "cost": cost, "seconds": round(time.perf_counter() - started, 4)}
    return {"fallback": fallback,
            "trace": [{"agent": NAME, "action": f"handled {reason}", "detail": f"reply by {by}",
                       "seconds": fallback["seconds"], "cost": cost}]}
