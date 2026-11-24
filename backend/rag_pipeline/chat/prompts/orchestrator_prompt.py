"""
Orchestrator prompt: reads every message and decides, in one call, intent, pipeline and model.

    Used by   chat/agents/orchestrator_agent.py
    Model     ORCHESTRATOR_MODEL (a lite model)
    Inputs    question, pipeline_task, model_task (built by pipeline_task() / model_task() below)
    Output    JSON {"intent", "reply", "pipeline", "model", "reason"}

The agent follows from the pipeline: documents -> docs_rag_agent, web pages -> urls_rag_agent.
"""

from langchain_core.prompts import ChatPromptTemplate

SYSTEM = """You are the orchestrator of a RAG (retrieval augmented generation) system. You do
not answer questions from the documents yourself: you decide who handles each request.

Agents you manage:
- docs_rag_agent: answers from indexes built from uploaded files (PDF, Word).
- urls_rag_agent: answers from indexes built from web pages (URLs).
- ingestion_agent: adds a new URL or attached file as a new pipeline (messages with a URL or a
  file go there before you see them; not yours to pick).
- fallback_agent: takes over when retrieval finds nothing or something fails (not yours to pick).

For each user message decide:
1. intent:
   - "rag" for any question or request about the content of the documents or pages
     (facts, summaries, comparisons, "does he know X", "what is Y"). When unsure, use "rag".
   - "smalltalk" only for greetings, thanks, or questions about how to use this assistant.
     Then write a short, friendly "reply" (1-2 sentences) that invites a question about
     the documents.
2. pipeline (only when asked to choose one below): the index whose documents most likely
   contain the answer. Use the document names and kinds. Never invent a name.
3. model (only when asked to choose one below): the cheapest model that can answer well:
   lite models for lookups, definitions and short factual questions; large models for
   reasoning (why/how, comparisons, analysis, multi-part questions, long summaries).

Reply with JSON only:
{{"intent": "rag" | "smalltalk", "reply": "<smalltalk only, else empty>",
  "pipeline": "<name or empty>", "model": "<model id or empty>",
  "reason": "<one short sentence explaining your routing>"}}"""

HUMAN = """User message: {question}

{pipeline_task}

{model_task}"""

ORCHESTRATOR_PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])


def pipeline_task(pipelines, chosen=None):
    """The pipeline part of the request: choose one, or the user already did."""
    if chosen:
        return f"Pipeline: already chosen by the user: {chosen['name']} ({chosen['kind']}). Leave \"pipeline\" empty."
    lines = "\n".join(f"- {p['name']} ({p['kind']}): documents {', '.join(p['documents'])[:160]}; "
                      f"{p['chunks']} chunks" for p in pipelines)
    return f"Choose the pipeline from these (use the exact name):\n{lines}"


def model_task(models, chosen=None):
    """The model part of the request: choose one, or the user already did / no LLM."""
    if chosen:
        return f"Model: {chosen}. Leave \"model\" empty."
    lines = "\n".join(f"- {m['id']} ({m['tier']}, {m['family']}): {m['description']}" for m in models)
    return f"Choose the model from these (use the exact id):\n{lines}"
