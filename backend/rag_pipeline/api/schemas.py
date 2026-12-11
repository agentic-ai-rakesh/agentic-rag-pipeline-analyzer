"""Request and response models of the RAG pipeline API."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class FlowStep(BaseModel):
    name: str
    title: str
    status: str  # done, current or pending
    summary: str
    params: Optional[dict[str, Any]] = None  # the values selected when the stage last ran
    auto: Optional[bool] = None  # ran with recommended values by auto-run
    # Seconds the user took to fill the form, and the stage took to run (last run).
    input_seconds: Optional[float] = None
    processing_seconds: Optional[float] = None
    runs: Optional[int] = None  # retrieval: number of questions asked
    total_input_seconds: Optional[float] = None
    total_processing_seconds: Optional[float] = None


class FlowAsk(BaseModel):
    step: str
    title: str
    description: str
    fields: list[dict[str, Any]]
    submit_label: str
    # values, reasons, signals (what was measured) and notes, from analyzer/advisor.py
    recommendation: Optional[dict[str, Any]] = None


class FlowResponse(BaseModel):
    session_id: str
    current_step: str
    steps: list[FlowStep]
    ask: FlowAsk
    ran: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    results: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    # waiting_seconds (current form shown so far), total_input_seconds, total_processing_seconds
    timing: dict[str, float] = {}
    message: str = ""
    auto_stopped: Optional[bool] = None  # auto_step: the stage failed, auto-run stops there


class AskRequest(BaseModel):
    query: str
    pipeline: Optional[str] = Field(None, description='Name of a saved index (GET /rag/ask lists them), '
                                                      'or "auto" to let the orchestrator agent choose')
    session_id: Optional[str] = Field(None, description="Or: a flow whose 7 stages are done")
    top_k: Optional[int] = Field(None, gt=0, le=50)
    llm: bool = Field(False, description="Also write an answer with an LLM from the retrieved chunks")
    model: Optional[str] = Field(None, description='"auto" (model routing) or a model id from GET /rag/ask')
    cache: Optional[str] = Field(None, description="none, exact, semantic or hybrid (default ANSWER_CACHE_MODE)")
    cache_threshold: Optional[float] = Field(None, ge=0.5, le=1.0,
                                             description="Semantic match needed to reuse an answer")
    query_rewrite: str = Field("off", description="Understand the query with an LLM: off (default), "
                                                  "fallback (only when search finds nothing) or always")
    # Chat history in MongoDB (chat_store.py)
    save_chat: bool = Field(True, description="Save this question in the chat history")
    chat_id: Optional[str] = Field(None, description="Chat session to add it to; empty = a new session")
    input_seconds: float = Field(0.0, ge=0, description="Time the user spent typing (measured by the UI)")
    pipeline_label: Optional[str] = Field(None, description="How the UI names the pipeline")
    model_label: Optional[str] = Field(None, description="How the UI names the model")
    retry: bool = Field(False, description="A retry the fallback agent proposed and the user allowed "
                                           "(it never proposes another retry for a retry)")


class ChatRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
