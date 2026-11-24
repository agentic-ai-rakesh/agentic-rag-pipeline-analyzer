"""
Answer a question with a finished pipeline (POST /rag/ask, used by the Query/Prompt
agents): answer cache, optional LLM query rewrite, retrieval, then the LLM answer.
"""

import json
import time


from lang_smith import tracing
from rag_pipeline.chat import llm_answer
from rag_pipeline.utils import guardrails
from rag_pipeline.utils import vector_store
from rag_pipeline.utils.embd import tokenize
from rag_pipeline.analyzer.stages.retrieval import run_retrieval, vocabulary
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.analyzer.session import get_session
from rag_pipeline.chat.saved_pipelines import pipeline_session


def _llm_answer(query, contexts, result, model, answer_prompt=None, decision=None):
    """
    Route to a model and answer from the chunks; adds its steps to step_timings.
    `decision` = a model already chosen (by the orchestrator agent); `answer_prompt` = the
    agent's own prompt template.
    """
    import model_router
    steps = result["step_timings"]
    if result["guardrails"].get("blocked") or not contexts:
        return {"called": False, "text": "",
                "message": "The LLM was not called: " + (
                    "the guardrails blocked the question." if result["guardrails"].get("blocked")
                    else "no chunk passed the min score, so there is no context to answer from.")}
    # What the guardrails masked before the chunks reach the LLM (never sent to it).
    protected = sorted({kind for item in result["results"] for kind in item["redactions"]})
    low = result["guardrails"].get("confidence") == "low"
    try:
        if decision is None:
            decision = model_router.route(query, model or model_router.AUTO, retrieved=len(contexts))
        if decision["mode"] == "auto" and decision["by"] != "orchestrator":
            steps.append({"name": "route_model", "title": "Route model (auto)",
                          "detail": f"{decision['router_model'] if decision['by'] == 'llm' else 'rules'}"
                                    f" → {decision['model']}", "seconds": decision["seconds"]})
        reply = llm_answer.answer(query, contexts, decision, protected=protected, partial=low,
                                  prompt=answer_prompt)
    except model_router.LLMError as exc:
        return {"called": True, "text": "", "error": str(exc), "message": f"LLM failed: {exc}",
                "protected": protected}
    steps.append({"name": "llm_answer", "title": "LLM answer",
                  "detail": f"{reply['name']} · {reply['usage']['prompt_tokens']}+"
                            f"{reply['usage']['completion_tokens']} tokens",
                  "seconds": reply["seconds"]})
    costs = [c for c in (decision.get("cost"), reply["cost"]) if c is not None]
    return {"called": True, "text": reply["text"], "message": "",
            "model": reply["model"], "name": reply["name"], "tier": decision["tier"],
            "family": decision["family"], "mode": decision["mode"], "routed_by": decision["by"],
            "reason": decision["reason"], "router_model": decision.get("router_model"),
            "fallback_from": reply["fallback_from"], "errors": reply["errors"],
            "usage": reply["usage"], "router_usage": decision.get("usage"),
            "cost": round(sum(costs), 6) if costs else None,
            # Shown with the answer: what was withheld, and whether retrieval was a partial match.
            "protected": protected, "partial": low,
            "notices": _llm_notices(protected, low, result)}


PII_LABELS = {"PERSON": "names", "EMAIL_ADDRESS": "email addresses", "PHONE_NUMBER": "phone numbers",
              "CREDIT_CARD": "card numbers", "IP_ADDRESS": "IP addresses", "US_SSN": "SSNs",
              "URL": "links", "LOCATION": "locations"}


def _llm_notices(protected, low, result):
    """Plain-language notes for the answer card: privacy masking and partial matches."""
    notices = []
    if protected:
        kinds = ", ".join(PII_LABELS.get(k, k.lower()) for k in protected)
        notices.append({"kind": "protected", "text": (
            f"🔒 Protected details: {kinds} were masked by the guardrails before the chunks were "
            "sent to the LLM, so the answer leaves them out and gives everything else. To see them, "
            "turn off PII redaction at the Guardrails stage (only for documents you may share).")})
    if low:
        top = max((r["similarity"] for r in result["results"]), default=0.0)
        notices.append({"kind": "partial", "text": (
            f"🧩 Partial answer: the best chunk matched your question at {top:.2f}, below the "
            "confidence threshold, so the documents may cover only part of it. The answer says "
            "which parts it could not find. Try a more specific question, or raise Top K.")})
    return notices


def _cache_scope(session, source, params, llm, model):
    """Everything besides the question that shaped an answer (see semantic_cache.py)."""
    import hashlib
    if source["kind"] == "saved":
        index_path = vector_store.VECTOR_STORE_DIR / f"{vector_store.safe_name(source['name'])}.faiss"
        pipeline_path = index_path.with_name(f"{index_path.stem}.pipeline.json")
        where = f"saved={source['name']}@{index_path.stat().st_mtime:.0f}" + (
            f"/{pipeline_path.stat().st_mtime:.0f}" if pipeline_path.is_file() else "")
    else:
        where = f"session={session.id}"
    settings = json.dumps({k: v for k, v in session.params.items() if k != "retrieval"},
                          sort_keys=True, default=str)
    settings += json.dumps({k: v for k, v in params.items() if k != "query"}, sort_keys=True, default=str)
    digest = hashlib.sha256(settings.encode()).hexdigest()[:16]
    return f"{where}|settings={digest}|llm={'yes' if llm else 'no'}|model={(model or 'auto') if llm else '-'}"


QUERY_REWRITE_MODES = {
    "off": "Off: normal search",
    "fallback": "Only when search finds nothing",
    "always": "Always: rewrite before searching",
}


def _rewrite(session, text):
    """The LLM's rewrite of `text` (already PII-masked by the guardrails) into search words."""
    import model_router
    vocab = vocabulary(session)
    missing = [w for w in tokenize(text) if w not in vocab]
    try:
        return llm_answer.rewrite_query(text, missing)
    except model_router.LLMError as exc:
        return {"error": str(exc)}


def _rewrite_step(info):
    return {"name": "query_rewrite", "title": "LLM query rewrite",
            "detail": (f"{info['name']} → “{info['query'][:60]}”" if info.get("query")
                       else f"failed: {info.get('error', '')[:80]}"),
            "seconds": info.get("seconds", 0.0)}


def _search_with_rewrite(session, query, params, mode):
    """
    run_retrieval with the optional LLM query rewrite (mode off, fallback or always).
    The answer LLM still gets the original question; only the search uses the rewrite.
    """
    if mode == "off":
        result, _ = run_retrieval(session, params, record=False, keep_context=True)
        result["query_rewrite"] = None
        return result
    guard = session.data["guard"]
    searched, _, blocked = guardrails.check_query(query, guard)
    info, first_steps = None, []
    if mode == "always" and not blocked:
        info = {**_rewrite(session, searched), "trigger": "always"}
        search = {**params, "query": info["query"]} if info.get("query") else params
        result, _ = run_retrieval(session, search, record=False, keep_context=True)
    else:
        result, _ = run_retrieval(session, params, record=False, keep_context=True)
        if mode == "fallback" and not blocked and not result["results"]:
            first_steps = [{"name": "first_search", "title": "First search (found nothing)",
                            "detail": "so the LLM rewrites the question",
                            "seconds": round(sum(st["seconds"] for st in result["step_timings"]), 4)}]
            info = {**_rewrite(session, result["guardrails"]["searched_query"] or searched),
                    "trigger": "no chunk passed the min score"}
            if info.get("query"):
                retry, _ = run_retrieval(session, {**params, "query": info["query"]},
                                         record=False, keep_context=True)
                info["helped"] = bool(retry["results"])
                result = retry
    if info:
        result["step_timings"] = first_steps + [_rewrite_step(info)] + result["step_timings"]
        if info.get("query"):  # show the original question, and how it was searched
            rq = result["retriever_query"]
            result["query"] = rq["question"] = query
            rq["llm_rewrite"] = info["query"]
            rq["changed"] = True
            rq["note"] = f"LLM rewrite ({info['name']}): {info['changes'] or 'rewritten'}. " + rq["note"]
    result["query_rewrite"] = info
    return result


def ask(query, **kwargs):
    """_ask, traced in LangSmith as rag_ask: the question in, what was found and each step's time out."""
    traced = {k: kwargs.get(k) for k in ("pipeline", "top_k", "llm", "model", "cache", "query_rewrite")}
    with tracing.span("rag_ask", inputs={"question": query, **traced},
                      metadata={"agent": kwargs.get("agent"), "pipeline": kwargs.get("pipeline")},
                      tags=["rag", kwargs.get("agent") or "direct"]) as run:
        answer = _ask(query, **kwargs)
        llm = answer.get("llm") or {}
        run.end(outputs={
            "chunks": len(answer["results"]), "message": answer.get("message"),
            "confidence": (answer.get("guardrails") or {}).get("confidence"),
            "cache_hit": bool((answer.get("cache") or {}).get("hit")),
            "model": llm.get("name"), "answer": (llm.get("text") or "")[:2000],
            "processing_seconds": answer["processing_seconds"], "load_seconds": answer["load_seconds"],
            "steps": [{"step": st["title"], "detail": st["detail"], "seconds": st["seconds"]}
                      for st in answer.get("step_timings", [])]})
        return answer


def _ask(query, pipeline=None, session_id=None, top_k=None, llm=False, model=None,
         cache=None, cache_threshold=None, query_rewrite="off", answer_prompt=None,
         decision=None, agent=None):
    """
    Answer a question with a finished pipeline: a saved one (pipeline=name) or this
    browser's flow (session_id) once its 7 stages are done. Returns the retrieval
    result plus which pipeline and settings were used. With llm=True a model
    (model = an id from model_router/models.json, or "auto" for model routing) also writes
    an answer from the retrieved chunks; see model_router.py. cache = none, exact or
    semantic (default ANSWER_CACHE_MODE) reuses earlier answers; see semantic_cache.py.
    query_rewrite = off (default), fallback (a lite LLM rewrites the question into
    search words when the search finds nothing) or always (before every search).
    The agents (chat/agents/) pass answer_prompt (their own prompt template), decision (the
    model the orchestrator chose) and agent (their name, part of the cache scope).
    """
    from rag_pipeline.chat import semantic_cache

    query = (query or "").strip()
    if not query:
        raise FlowError("Type a question.")
    load_seconds, load_steps = 0.0, []
    if session_id:
        try:
            session = get_session(session_id)
        except KeyError as exc:
            raise FlowError(exc.args[0]) from exc
        if "retrieval" not in session.results:
            raise FlowError("This flow isn't finished: complete all 7 stages (ask one question at "
                            "Retrieval) first.")
        source = {"kind": "session", "name": ", ".join(d["name"] for d in session.data["documents"]),
                  "settings_from": "this flow"}
    elif pipeline:
        loading = time.time()
        session = pipeline_session(pipeline)  # instant when already loaded
        load_seconds = time.time() - loading
        if load_seconds > 0.05:  # loaded now, not from the cache
            load_steps = session.data.get("load_steps", [])
        source = {"kind": "saved", "name": pipeline, "settings_from": session.data["settings_from"],
                  "saved_at": session.data.get("pipeline_saved_at")}
    else:
        raise FlowError("Pick a pipeline: a saved index, or this session's finished flow.")

    params = {**session.params["retrieval"], "query": query}
    if top_k:
        params["top_k"] = int(top_k)
    started = time.time()
    mode = cache or semantic_cache.DEFAULT_MODE
    if mode not in semantic_cache.MODES:
        raise FlowError(f"cache must be one of: {', '.join(semantic_cache.MODES)}.")
    threshold = float(cache_threshold or (semantic_cache.HYBRID_THRESHOLD if mode == "hybrid"
                                          else semantic_cache.THRESHOLD))
    query_rewrite = query_rewrite or "off"
    if query_rewrite not in QUERY_REWRITE_MODES:
        raise FlowError(f"query_rewrite must be one of: {', '.join(QUERY_REWRITE_MODES)}.")
    scope = (_cache_scope(session, source, params, llm, model) + f"|rewrite={query_rewrite}"
             + (f"|agent={agent}" if agent else ""))
    hit, info = semantic_cache.lookup(query, scope, mode, threshold)
    lookup_step = {"name": "cache_lookup", "title": "Answer cache",
                   "detail": (f"{info['method']} hit" + (f" {info['similarity']:.2f}" if info["method"] == "semantic" else "")
                              if hit else f"{mode} · miss"
                              + (f" ({info['why']})" if mode == "hybrid" and info.get("why")
                                 else f" (closest {info['closest']:.2f})" if info["closest"] is not None else "")),
                   "seconds": info["seconds"]}
    if hit:  # the earlier answer, with this question's own timing
        cached = hit["answer"]
        old = cached.get("llm") or {}
        return {**cached,
                "query": query,
                "step_timings": [lookup_step],
                "processing_seconds": round(time.time() - started, 3),
                "load_seconds": round(load_seconds, 3) if load_seconds > 0.05 else 0.0,
                "load_steps": load_steps,
                "cache": {**info, "hit": True, "saved_at": time.strftime(
                              "%Y-%m-%d %H:%M:%S", time.localtime(hit["saved_at"])),
                          "saved_seconds": cached["processing_seconds"],
                          "saved_cost": old.get("cost"), "hits": hit["hits"]}}

    result = _search_with_rewrite(session, query, params, query_rewrite)
    contexts = result.pop("_contexts")
    result["llm"] = _llm_answer(query, contexts, result, model, answer_prompt, decision) if llm else None
    if mode != "none":
        result["step_timings"].insert(0, lookup_step)
    guard = session.data["guard"]
    answer = {
        **result,
        "pipeline": {**source, "documents": [d["name"] for d in session.data["documents"]],
                     "chunks": len(session.data["chunks"])},
        "settings": {
            "chunking": session.params.get("chunking", {}),
            "embedding": session.params.get("embedding", {}),
            "vector_store": {k: v for k, v in (session.results.get("vector_store") or {}).items()
                             if k in ("index_type", "vectors", "dimension")},
            "guardrails": {"enabled": guard.enabled, "engine": guard.engine},
            "retrieval": {k: v for k, v in params.items() if k != "query"},
        },
        # The question's own processing, and the one-time load of the pipeline (0 if cached).
        "processing_seconds": round(time.time() - started, 3),
        "load_seconds": round(load_seconds, 3) if load_seconds > 0.05 else 0.0,
        # The one-time load, step by step (empty when the pipeline was already loaded).
        "load_steps": load_steps,
    }
    # Keep good answers only: not blocked, with chunks, and no LLM error.
    cacheable = (mode != "none" and result["results"] and not result["guardrails"].get("blocked")
                 and not (result["llm"] and (result["llm"].get("error") or not result["llm"].get("text"))))
    if cacheable:
        semantic_cache.store(query, scope, {k: v for k, v in answer.items()
                                            if k not in ("load_steps", "load_seconds")})
    answer["cache"] = {**info, "hit": False, "stored": bool(cacheable)}
    return answer
