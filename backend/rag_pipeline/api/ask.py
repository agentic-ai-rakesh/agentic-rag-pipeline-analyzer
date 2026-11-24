"""
Questions to a finished pipeline, through the agents (rag_pipeline/chat/agents/):

    GET /rag/ask              the pipelines, models and agents
    POST /rag/ask             a question (a URL in it is added first: ingestion agent)
    POST /rag/ask/upload      a question with a .pdf/.docx to add
    DELETE /rag/ask/cache     clear the answer cache
    DELETE /rag/indexes/{n}   delete a saved index
Each question is saved to the chat history (chats.py).
"""

import json
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from rag_pipeline.chat import saved_pipelines
from rag_pipeline.api.schemas import AskRequest

router = APIRouter(prefix="/rag", tags=["RAG pipeline: ask"])


@router.get("/ask")
def ask_pipelines():
    """
    Pipelines you can ask (saved indexes; `completed` ones keep their full flow
    settings) and the LLMs for "Ask query with LLM" (`available` = key or Ollama ready).
    """
    import model_router
    from rag_pipeline.chat import semantic_cache
    from rag_pipeline.chat.agents import docs_rag_agent, fallback_agent, ingestion_agent, orchestrator_agent, urls_rag_agent
    agents = [{"name": a.NAME, "title": a.TITLE, "task": getattr(a, "DESCRIPTION", a.__doc__.strip().split("\n")[0])}
              for a in (orchestrator_agent, docs_rag_agent, urls_rag_agent, ingestion_agent, fallback_agent)]
    return {"pipelines": saved_pipelines.list_pipelines(), "models": model_router.list_models(), "agents": agents,
            "router_model": model_router.ROUTER_MODEL, "cache": semantic_cache.stats()}


@router.delete("/indexes/{name}")
def delete_index(name: str):
    """
    Permanently delete a saved vector index: its FAISS file, chunks/metadata and pipeline
    settings, plus the answers cached for it. Chat history that used it is kept.
    """
    try:
        return saved_pipelines.delete_pipeline(name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


@router.delete("/ask/cache")
def clear_answer_cache():
    """Forget every cached answer (see semantic_cache.py)."""
    from rag_pipeline.chat import semantic_cache
    return {"cleared": semantic_cache.clear()}


@router.post("/ask")
def ask(request: AskRequest):
    """
    Ask a question of a finished pipeline, without the setup flow: the same search
    and guardrails as Retrieval (step 7), with the settings that pipeline used. A URL in
    the message is added as a new pipeline first (the ingestion agent).
    """
    return _answer(request)


MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@router.post("/ask/upload")
async def ask_with_file(payload: str = Form(..., description="The POST /rag/ask JSON body, as a string"),
                        file: UploadFile = File(..., description="A .pdf or .docx to add (ingestion agent)")):
    """Like POST /rag/ask, with a file attached in the chat: the ingestion agent adds it first."""
    try:
        request = AskRequest(**json.loads(payload))
    except (ValueError, TypeError) as exc:
        raise HTTPException(400, f"Bad payload: {exc}") from exc
    if not (file.filename or "").lower().endswith((".pdf", ".docx")):
        raise HTTPException(400, "Attach a .pdf or .docx file.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 25 MB.")
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="rag_upload_"))
    path = folder / Path(file.filename).name
    path.write_bytes(content)
    try:
        return _answer(request, upload={"filename": file.filename, "path": str(path)})
    finally:
        path.unlink(missing_ok=True)
        folder.rmdir()


def _answer(request, upload=None):
    from rag_pipeline.chat.agents import orchestrator_agent

    if not request.query.strip() and not upload:
        raise HTTPException(400, "Type a question.")
    # The orchestrator agent handles every message (chat/agents/orchestrator_agent.py): it picks
    # the pipeline (pipeline "auto"), the agent and, in auto routing, the model; the
    # fallback agent answers politely when nothing is found or something fails.
    answer = orchestrator_agent.run({
        "query": request.query, "pipeline": request.pipeline, "session_id": request.session_id,
        "top_k": request.top_k, "llm": request.llm, "model": request.model,
        "cache": request.cache, "cache_threshold": request.cache_threshold,
        "query_rewrite": request.query_rewrite, "retry": request.retry, "upload": upload})
    answer["chat"] = None
    if request.save_chat:
        from rag_pipeline.chat import chat_store
        from pymongo.errors import PyMongoError

        route = (answer.get("agent") or {}).get("route") or {}
        params = {"pipeline": request.pipeline or f"session:{request.session_id}",
                  "pipeline_label": request.pipeline_label or request.pipeline or "this session's flow",
                  "routed_pipeline": route.get("pipeline"), "agent": route.get("agent"),
                  "retry": request.retry, "attachment": upload["filename"] if upload else None,
                  "answer_with": "llm" if request.llm else "without_llm",
                  "model": request.model if request.llm else None,
                  "model_label": request.model_label if request.llm else None,
                  "top_k": request.top_k, "cache": request.cache,
                  "cache_threshold": request.cache_threshold,
                  "query_rewrite": request.query_rewrite}
        try:  # the answer is returned even when the history can't be saved
            session = chat_store.save_turn(request.chat_id, request.query, params, answer,
                                           request.input_seconds)
            answer["chat"] = {"saved": True, "session": session}
        except (chat_store.ChatStoreError, PyMongoError) as exc:
            answer["chat"] = {"saved": False, "error": str(exc)[:300]}
    return answer
