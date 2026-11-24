"""
Saved pipelines for the Query/Prompt page: list them, load one (index, embedder,
guardrails and its settings; cached), and delete one.
"""

import json
import re
import threading
import time


from rag_pipeline.utils import vector_store
from rag_pipeline.analyzer.flow import stage_values
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.analyzer.session import FlowSession
from rag_pipeline.analyzer.stages.guardrails import run_guardrails
from rag_pipeline.analyzer.stages.source import finish_loaded_index, load_saved_index


_pipeline_cache = {}  # name -> (file times, background session)
_pipeline_lock = threading.Lock()


def pipeline_kind(documents):
    """urls (web pages only), docs (files only) or mixed."""
    urls = [d for d in documents if re.match(r"https?://", d, re.I)]
    return "urls" if urls and len(urls) == len(documents) else "docs" if not urls else "mixed"


def list_pipelines():
    """Saved indexes for the Ask page; completed ones have their pipeline settings."""
    found = []
    for item in vector_store.saved_indexes():
        path = vector_store.VECTOR_STORE_DIR / f"{item['name']}.pipeline.json"
        pipeline = json.loads(path.read_text()) if path.is_file() else None
        found.append({**item, "completed": pipeline is not None,
                      "kind": pipeline_kind(item["documents"]),
                      "saved_at": pipeline["saved_at"] if pipeline else None,
                      "retrieval": (pipeline or {}).get("settings", {}).get("retrieval")})
    return found


def pipeline_session(name):
    """A background session with a saved index and its pipeline settings, cached."""
    index_path = vector_store.VECTOR_STORE_DIR / f"{vector_store.safe_name(name)}.faiss"
    pipeline_path = index_path.with_name(f"{index_path.stem}.pipeline.json")
    if not index_path.is_file():
        raise FlowError(f"No saved index named {name!r}.")
    stamp = (index_path.stat().st_mtime,
             pipeline_path.stat().st_mtime if pipeline_path.is_file() else 0)
    with _pipeline_lock:
        cached = _pipeline_cache.get(name)
        if cached and cached[0] == stamp:
            return cached[1]
        session = FlowSession(id=f"ask:{name}", folder="")
        load_steps, clock = [], time.perf_counter()
        load_saved_index(session, name)
        loaded = session.data["_loaded"]
        load_steps.append({"name": "load_index", "title": "Load index & embedder",
                           "detail": f"{len(loaded['chunks'])} chunks · "
                                     f"{(loaded['settings'].get('embedding') or {}).get('embedding', '?')}",
                           "seconds": round(time.perf_counter() - clock, 4)})
        clock = time.perf_counter()
        finish_loaded_index(session)
        load_steps.append({"name": "prepare", "title": "Prepare chunks & abbreviations",
                           "detail": "", "seconds": round(time.perf_counter() - clock, 4)})
        pipeline = json.loads(pipeline_path.read_text()) if pipeline_path.is_file() else None
        settings = (pipeline or {}).get("settings", {})
        clock = time.perf_counter()
        run_guardrails(session, stage_values(session, "guardrails", settings.get("guardrails", {})))
        guard = session.data["guard"]
        load_steps.append({"name": "guardrails_setup", "title": "Set up guardrails",
                           "detail": guard.engine if guard.enabled else "off",
                           "seconds": round(time.perf_counter() - clock, 4)})
        session.data["load_steps"] = load_steps
        retrieval = stage_values(session, "retrieval", {**settings.get("retrieval", {}), "query": "-"})
        retrieval.pop("query", None)
        session.params["retrieval"] = retrieval
        session.data["settings_from"] = "pipeline" if pipeline else "recommended"
        session.data["pipeline_saved_at"] = (pipeline or {}).get("saved_at")
        _pipeline_cache[name] = (stamp, session)
        return session


def delete_pipeline(name):
    """Delete a saved index and its pipeline settings, and forget what was cached for it."""
    from rag_pipeline.chat import semantic_cache
    removed = vector_store.delete(name)
    with _pipeline_lock:
        _pipeline_cache.pop(vector_store.safe_name(name), None)
        _pipeline_cache.pop(name, None)
    answers = semantic_cache.forget_pipeline(vector_store.safe_name(name))
    return {"deleted": vector_store.safe_name(name), "files": removed, "cached_answers_removed": answers}
