"""
LangSmith tracing for the pipeline (read back by the Pipeline Watch page, watch_page.py).

Enabled when .env has LANGSMITH_TRACING=true and LANGSMITH_API_KEY. Runs go to the
project LANGSMITH_PROJECT (default rag-pipeline-analyzer):

    stage:<name>     each RAG Pipeline Analyzer stage (source, chunking, embedding,
                     vector_store, evals, guardrails, retrieval): its settings, a short
                     summary and its time; also when the ingestion agent builds a pipeline
    query_prompt     each Query/Prompt message: the LangGraph agent workflow, with the
                     agents (orchestrator_agent, docs_rag_agent, ...) as child runs
    rag_ask          the RAG pipeline inside an agent: cache, search, rerank, answer,
                     with every step's time
    llm:<model id>   every LLM call (LiteLLM): messages, answer, tokens and cost

Uploaded file bytes are never traced. Tracing problems never break the app: LangSmith
sends in the background, and with tracing off every span is a no-op.
"""

import contextlib
import functools
import os

from utils import config  # noqa: F401  (loads the repo's .env)
os.environ.setdefault("LANGSMITH_PROJECT", "rag-pipeline-analyzer")
PROJECT = os.environ["LANGSMITH_PROJECT"]


def enabled():
    return (os.getenv("LANGSMITH_TRACING", "").lower() == "true"
            and bool(os.getenv("LANGSMITH_API_KEY")))


class _NoRun:
    """Stands in for a LangSmith run when tracing is off."""

    def end(self, **kwargs):
        pass

    def add_metadata(self, metadata):
        pass


@contextlib.contextmanager
def span(name, run_type="chain", inputs=None, metadata=None, tags=None):
    """
    A traced block: `with span("stage:chunking", inputs={...}) as run: ...; run.end(outputs={...})`.
    Nested spans (and LangChain/LangGraph runs) become its children.
    """
    if not enabled():
        yield _NoRun()
        return
    try:
        from langsmith import trace
        manager = trace(name, run_type=run_type, inputs=inputs or {}, metadata=metadata or {},
                        tags=tags or [], project_name=PROJECT)
        run = manager.__enter__()
    except Exception:  # LangSmith not installed or misconfigured: run untraced
        yield _NoRun()
        return
    try:
        yield run
    except BaseException as exc:
        manager.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        manager.__exit__(None, None, None)


@functools.lru_cache(maxsize=1)
def client():
    """One LangSmith client for the process (it keeps its connections open)."""
    from langsmith import Client
    return Client()
