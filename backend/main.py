"""
FastAPI backend: one app for both apps.

    /rag/...        the RAG pipeline (rag_pipeline/api.py)
    /products/...   product search (product_search/api.py)
    /health         status, the pipeline's steps, guardrail engines
    /watch/...      LangSmith traces for the Pipeline Watch page (lang_smith/api.py)

Run from the repo root (backend/ is the import root):
    .venv/bin/python -m uvicorn main:app --app-dir backend --reload   # http://localhost:8000/docs
or simply: make api
"""

import threading

from fastapi import FastAPI

import model_router
from lang_smith.api import router as watch_router
from product_search.api import router as product_router
from rag_pipeline import analyzer, main_rag
from rag_pipeline.utils import guardrails
from rag_pipeline.api import router as rag_router

app = FastAPI(title="RAG Pipeline Analyzer API")
app.include_router(rag_router)
app.include_router(product_router)
app.include_router(watch_router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "steps": analyzer.STEP_NAMES,
        "pdfs": sorted(pdf.name for pdf in main_rag.PDF_FOLDER.glob("*.pdf")),
        "guardrail_engines": guardrails.engine_status(),
    }


# LiteLLM takes a few seconds to import; load it in the background so the first
# "Ask query with LLM" doesn't wait for it.
threading.Thread(target=model_router.warm_up, daemon=True).start()
