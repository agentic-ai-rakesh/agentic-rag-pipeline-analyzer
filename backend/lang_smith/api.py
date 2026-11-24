"""
Pipeline Watch API (mounted by backend/main.py): the LangSmith traces of both apps,
read back for the frontend's Pipeline Watch page.

    GET /watch/status             tracing on or off, the project and its URL
    GET /watch/runs?hours=24      messages, stages, agents, RAG runs and LLM calls
    GET /watch/trace/{trace_id}   every run of one trace (and a link to one run)
    DELETE /watch/runs?confirm=true   delete every trace (the whole LangSmith project)
"""

from typing import Optional

from fastapi import APIRouter, HTTPException

from lang_smith import tracing, watch_data

router = APIRouter(prefix="/watch", tags=["Pipeline Watch"])



@router.get("/status")
def watch_status():
    """Whether tracing is on, the LangSmith project, and its URL."""
    on = tracing.enabled()
    return {"enabled": on, "project": tracing.PROJECT, "url": watch_data.project_url() if on else None,
            "agents": watch_data.AGENTS, "stages": watch_data.STAGES}


@router.get("/runs")
def watch_runs(hours: float = 24):
    """The traced runs of the last `hours`: messages, stages, agents, RAG runs and LLM calls."""
    if not tracing.enabled():
        raise HTTPException(503, "Tracing is off: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env.")
    try:
        return watch_data.load(hours)
    except Exception as exc:
        raise HTTPException(502, f"Couldn't read from LangSmith: {exc}") from exc


@router.delete("/runs")
def delete_watch_runs(confirm: bool = False):
    """
    Delete all Pipeline Watch data: the LangSmith project with every trace in it (LangSmith
    can't delete single runs). Needs ?confirm=true, so it can't happen by accident.
    """
    if not confirm:
        raise HTTPException(400, f"This deletes the LangSmith project {tracing.PROJECT} and every trace in it, "
                                 "and can't be undone: call it with ?confirm=true.")
    if not tracing.enabled():
        raise HTTPException(503, "Tracing is off: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env.")
    try:
        return watch_data.delete_all()
    except Exception as exc:
        raise HTTPException(502, f"Couldn't delete from LangSmith: {exc}") from exc


@router.get("/trace/{trace_id}")
def watch_trace(trace_id: str, run_id: Optional[str] = None):
    """Every run of one trace (oldest first), and a LangSmith link to `run_id`."""
    try:
        return {"runs": watch_data.trace(trace_id), "url": watch_data.run_url(run_id) if run_id else None}
    except Exception as exc:
        raise HTTPException(502, f"Couldn't read from LangSmith: {exc}") from exc
