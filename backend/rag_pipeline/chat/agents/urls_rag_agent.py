"""
URLs RAG agent: owns every question about pipelines built from web pages (articles,
documentation, wiki pages downloaded by URL).

Task (DESCRIPTION below):
    1. run the URL pipeline: answer cache, input guardrails, requery, hybrid search
       over the FAISS index, rerank, output guardrails, and the optional LLM query
       rewrite;
    2. if an LLM answer was asked for, write it with the web pages prompt
       (prompts/urls_rag_prompt.py): grounded, cited [1], [2], page clutter
       ignored, time-sensitive facts given "as of the indexed page";
    3. report what it found; when it found nothing or failed, the orchestrator's
       graph hands over to the fallback agent.
"""

from rag_pipeline.chat.agents.rag_common import run_rag
from rag_pipeline.chat.prompts.urls_rag_prompt import URLS_RAG_PROMPT

NAME = "urls_rag_agent"
TITLE = "🌐 URLs RAG agent"
DESCRIPTION = ("Answer questions from indexes built from web pages (URLs): run the URL pipeline "
               "(answer cache, guardrails, requery, hybrid search, rerank) and write a grounded answer "
               "that cites the page chunks and notes that pages reflect the time they were downloaded.")


def run(state):
    """LangGraph node."""
    return run_rag(state, NAME, URLS_RAG_PROMPT)
