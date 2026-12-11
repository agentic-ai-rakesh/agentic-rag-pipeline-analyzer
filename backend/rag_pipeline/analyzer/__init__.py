"""
The RAG Pipeline Analyzer page (/, POST /rag/flow): build a pipeline stage by stage.

    session.py     each browser's progress (FlowSession), STEPS
    forms.py       form field helpers
    stages/       one file per stage: source, chunking, embedding, vector_store,
                   evals, guardrails, retrieval (ask_<stage>() form, run_<stage>())
    flow.py        describe / submit / auto_run / auto_step / goto / apply_best, recommendations,
                   saving the finished pipeline
    advisor.py     recommended settings, eval_metrics.py  test sets and metrics
"""

from rag_pipeline.analyzer.session import (  # noqa: F401
    STEP_NAMES, STEP_TITLES, STEPS, FlowError, FlowSession, end_session, get_session, new_session)
from rag_pipeline.analyzer.flow import (  # noqa: F401
    apply_best, auto_run, auto_step, describe, goto, index_name, save_pipeline, stage_values, submit)

__all__ = ["STEP_NAMES", "STEP_TITLES", "STEPS", "FlowError", "FlowSession", "end_session",
           "get_session", "new_session", "apply_best", "auto_run", "auto_step", "describe", "goto",
           "index_name", "save_pipeline", "stage_values", "submit"]
