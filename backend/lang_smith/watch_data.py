"""
Reads the pipeline's LangSmith runs (see tracing.py) for the Pipeline Watch page, as
plain rows the page turns into numbers, charts and tables.
"""

import itertools
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from langsmith.utils import LangSmithNotFoundError

from lang_smith import tracing

STAGES = {"source": "Document", "chunking": "Chunking", "embedding": "Embeddings",
          "vector_store": "Vector store", "evals": "Evals", "guardrails": "Guardrails",
          "retrieval": "Retrieval"}
AGENTS = {"orchestrator_agent": "🧭 Orchestrator", "docs_rag_agent": "📄 Docs RAG agent",
          "urls_rag_agent": "🌐 URLs RAG agent", "ingestion_agent": "📥 Ingestion agent",
          "fallback_agent": "🛟 Fallback agent"}
LIMIT = 1000


def _seconds(run):
    return (run.end_time - run.start_time).total_seconds() if run.end_time and run.start_time else None


def _row(run):
    return {"id": str(run.id), "trace_id": str(run.trace_id), "name": run.name,
            "start": run.start_time.replace(tzinfo=timezone.utc) if run.start_time else None,
            "seconds": _seconds(run), "status": run.status, "error": (run.error or "")[:300],
            "tokens": run.total_tokens or 0, "cost": float(run.total_cost or 0),
            "inputs": run.inputs or {}, "outputs": run.outputs or {},
            "metadata": (run.extra or {}).get("metadata", {}), "parent": run.parent_run_id}


def _list(**kwargs):
    # list_runs() is deprecated in favour of the async client.runs.query(); it works
    # until 2027 and keeps this page simple. Move to runs.query() before then.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # LangSmith returns 100 runs per page; the client pages on until LIMIT.
        runs = tracing.client().list_runs(project_name=tracing.PROJECT, **kwargs)
        try:
            return [_row(r) for r in itertools.islice(runs, LIMIT)]
        except LangSmithNotFoundError:  # the project was deleted and nothing was traced since
            return []


def load(hours):
    """{messages, stages, agents, rag, llm} rows for the last `hours` (queried in parallel)."""
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    agents = ", ".join(f'"{name}"' for name in AGENTS)
    queries = {
        "messages": {"filter": 'eq(name, "query_prompt")'},
        "stages": {"filter": 'has(tags, "stage")'},
        "agents": {"filter": f"in(name, [{agents}])"},
        "rag": {"filter": 'eq(name, "rag_ask")'},
        "llm": {"run_type": "llm", "filter": 'has(tags, "llm")'},
    }
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        futures = {name: pool.submit(_list, start_time=since, **kwargs) for name, kwargs in queries.items()}
        return {name: future.result() for name, future in futures.items()}


def trace(trace_id):
    """Every run of one trace, oldest first."""
    rows = _list(trace_id=trace_id)
    return sorted(rows, key=lambda r: r["start"] or datetime.min.replace(tzinfo=timezone.utc))


def run_url(run_id):
    try:
        client = tracing.client()
        return client.get_run_url(run=client.read_run(run_id), project_name=tracing.PROJECT)
    except Exception:
        return None


def project_url():
    try:
        return tracing.client().read_project(project_name=tracing.PROJECT).url
    except Exception:
        return None


def delete_all():
    """
    Delete every trace: LangSmith can't delete single runs, so the whole project goes
    (messages, stages, agents, RAG runs, LLM calls). The next traced run creates it again.
    """
    client = tracing.client()
    try:
        project = client.read_project(project_name=tracing.PROJECT)
    except LangSmithNotFoundError:
        return {"project": tracing.PROJECT, "deleted": False, "runs_deleted": 0,
                "message": "Nothing to delete: the project has no traces."}
    runs = getattr(project, "run_count", None)
    client.delete_project(project_name=tracing.PROJECT)
    return {"project": tracing.PROJECT, "deleted": True, "runs_deleted": runs,
            "message": f"Deleted the LangSmith project {tracing.PROJECT} and all its traces."}
