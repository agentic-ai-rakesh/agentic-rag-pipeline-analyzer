"""
RAG pipeline API (mounted by backend/main.py):

    flow.py     POST /rag/flow: the pipeline step by step
    ask.py      /rag/ask..., /rag/indexes/{name}: questions to finished pipelines
    chats.py    /rag/chats...: the chat history
    schemas.py  request and response models
"""

from fastapi import APIRouter

from rag_pipeline.api import ask, chats, flow

router = APIRouter()
router.include_router(flow.router)
router.include_router(ask.router)
router.include_router(chats.router)
