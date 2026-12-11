"""
POST /rag/flow: the pipeline step by step, through one endpoint. Every call returns the
flow state and a form ("ask") for the next stage, so any UI (Streamlit's rag_page.py,
React later) can drive it:
    source → chunking → embedding → vector store → evals → guardrails → retrieval
"""

import json
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile

from rag_pipeline import analyzer
from rag_pipeline.api.schemas import FlowResponse

router = APIRouter(prefix="/rag", tags=["RAG pipeline: flow"])

FLOW_ACTIONS = ["start", "state", "submit", "auto_step", "goto", "apply_best", "end"]
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@router.post("/flow", response_model=FlowResponse, response_model_exclude_none=True)
def rag_flow_endpoint(
    action: str = Form("submit", description=" | ".join(FLOW_ACTIONS)),
    session_id: Optional[str] = Form(None, description="Returned by the start action"),
    step: Optional[str] = Form(None, description="Stage to submit or go to"),
    params: str = Form("{}", description="JSON object with the stage's field values"),
    file: Optional[UploadFile] = File(None, description="Document for the source stage"),
    stepwise: bool = Form(False, description="With auto_run at source: run only the source; "
                                             "then call auto_step once per stage"),
):
    """
    Drive the RAG pipeline one stage at a time (multipart form, so it can carry a file).

    - `start`: new session; the response asks for the document (source stage).
    - `submit`: process `step` with `params` (+ `file` for source); returns its
      result and the next stage's form. Re-submitting an earlier stage re-runs it
      and clears the stages after it. Source with `auto_run` runs every stage up to
      Retrieval with the recommended values, unless `stepwise` is true.
    - `auto_step`: run the current stage with its recommended values (one stage of
      auto-run), so a UI can show each stage running and its time.
    - `goto`: show a finished stage's form again, to change it.
    - `apply_best`: re-run chunking, embedding and the vector store with the best
      settings Evals' compare_settings found.
    - `state`: the current state, without changing anything.
    - `end`: delete the session and its uploaded files.
    """
    if action not in FLOW_ACTIONS:
        raise HTTPException(400, f"action must be one of: {', '.join(FLOW_ACTIONS)}.")
    if action == "start":
        return analyzer.describe(analyzer.new_session())
    if action == "end":
        analyzer.end_session(session_id)
        return Response(status_code=204)

    try:
        session = analyzer.get_session(session_id)
    except KeyError as exc:
        raise HTTPException(404, exc.args[0]) from exc
    if action == "state":
        return analyzer.describe(session)
    if action in ("apply_best", "auto_step"):
        try:
            return (analyzer.apply_best if action == "apply_best" else analyzer.auto_step)(session)
        except analyzer.FlowError as exc:
            raise HTTPException(400, str(exc)) from exc
    if not step:
        raise HTTPException(400, f"step is required for {action}.")

    try:
        if action == "goto":
            return analyzer.goto(session, step)
        try:
            values = json.loads(params or "{}")
        except json.JSONDecodeError as exc:
            raise analyzer.FlowError(f"params must be a JSON object: {exc}") from exc
        if not isinstance(values, dict):
            raise analyzer.FlowError("params must be a JSON object.")
        upload = None
        if file is not None and file.filename:
            content = file.file.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise analyzer.FlowError("The file is larger than 50 MB.")
            upload = (file.filename, content)
        return analyzer.submit(session, step, values, upload, chain=not stepwise)
    except analyzer.FlowError as exc:
        raise HTTPException(400, str(exc)) from exc
