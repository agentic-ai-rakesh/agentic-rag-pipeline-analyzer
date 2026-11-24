"""
Documents RAG agent: owns every question about pipelines built from uploaded files
(PDF, Word: CVs, reports, manuals, policies).

Task (DESCRIPTION below):
    1. run the document pipeline: answer cache, input guardrails (PII masking,
       injection checks), requery, hybrid search over the FAISS index, rerank,
       output guardrails, and the optional LLM query rewrite;
    2. if an LLM answer was asked for, write it with the documents prompt
       (prompts/docs_rag_prompt.py): grounded, cited [1], [2], partial answers
       allowed, masked details withheld;
    3. report what it found; when it found nothing or failed, the orchestrator's
       graph hands over to the fallback agent.
"""

from rag_pipeline.chat.agents.rag_common import run_rag
from rag_pipeline.chat.prompts.docs_rag_prompt import DOCS_RAG_PROMPT

NAME = "docs_rag_agent"
TITLE = "📄 Docs RAG agent"
DESCRIPTION = ("Answer questions from indexes built from uploaded documents (PDF, Word): run the "
               "document pipeline (answer cache, guardrails, requery, hybrid search, rerank) and write "
               "a grounded answer that cites the chunks.")


def run(state):
    """LangGraph node."""
    return run_rag(state, NAME, DOCS_RAG_PROMPT)
