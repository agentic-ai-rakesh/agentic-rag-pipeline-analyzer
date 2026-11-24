"""
Auto model routing prompt: pick the cheapest model that can answer the question well.

    Used by   model_router/router.py route() ("auto" model)
    Model     LLM_ROUTER_MODEL (a lite model)
    Inputs    models (the usable models with tier and description), question, retrieved
    Output    JSON {"model", "tier", "reason"}
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You route a user's question to the best language model. The question will be
answered from document chunks retrieved by a RAG pipeline.

Pick the cheapest model that can answer well:
- "lite" models for lookups, definitions, short factual or conceptual questions;
- "large" models for reasoning: why/how questions, comparisons, analysis,
  multi-part questions, code, or answers that combine many chunks.
Prefer a model whose description matches the question.

Models (only these ids are allowed):
{models}

Reply with JSON only: {{"model": "<id>", "tier": "lite" or "large", "reason": "<one short sentence>"}}"""

HUMAN = """Question: {question}
Retrieved chunks: {retrieved}"""

ROUTER_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
