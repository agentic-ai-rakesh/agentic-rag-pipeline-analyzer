# LangSmith tracing and Pipeline Watch: `backend/lang_smith/`

| File | Purpose |
|---|---|
| `tracing.py` | Sends runs to LangSmith: stages, agents, RAG steps, LLM calls (`span()`, `enabled()`) |
| `watch_data.py` | Reads the runs back as rows for the page |
| `api.py` | `GET /watch/status`, `GET /watch/runs`, `GET /watch/trace/{trace_id}`, `DELETE /watch/runs?confirm=true` (mounted by `backend/main.py`) |
| `frontend/lang_smith/watch_page.py` | The Pipeline Watch page (`/watch`), reads only the API |

Both apps trace through `tracing.py`: the RAG pipeline (stages, Query/Prompt agents),
the product search techniques, and every LLM call made by
[`backend/model_router/`](../model_router/README.md).

## Settings (`.env`, Keys and services section)

| Variable | Default | Meaning |
|---|---|---|
| `LANGSMITH_TRACING` | `true` | `false` stops tracing; the page then says so |
| `LANGSMITH_API_KEY` | (none) | Your LangSmith key |
| `LANGSMITH_PROJECT` | `rag-pipeline-analyzer` | Project the runs go to |
| `LANGSMITH_HIDE_INPUTS` / `LANGSMITH_HIDE_OUTPUTS` | (unset) | `true` keeps questions / answers out of the traces |

## What is traced, and the page

With `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` (the key from
`agentic_langgraph`), `backend/lang_smith/tracing.py` sends these runs to the LangSmith project
`LANGSMITH_PROJECT` (default `rag-pipeline-analyzer`):

| Run | What it holds |
|---|---|
| `stage:<name>` | each RAG Pipeline Analyzer stage (document, chunking, embeddings, vector store, evals, guardrails, retrieval), also when the ingestion agent builds a pipeline: its settings, a one-line result and its time |
| `query_prompt` | each Query/Prompt message: the LangGraph workflow, with every agent as a child run |
| `rag_ask` | the RAG pipeline inside an agent: chunks found, cache hit, confidence, the answer and every step's time |
| `llm:<model>` | every LLM call: messages, answer, tokens and cost |

Uploaded files are never traced (they go to the agents as a temp file path). Note
that questions, masked chunks and answers are sent to LangSmith; set
`LANGSMITH_HIDE_INPUTS=true` / `LANGSMITH_HIDE_OUTPUTS=true` to keep them out, or
`LANGSMITH_TRACING=false` to stop tracing.

The **Pipeline Watch** page (`frontend/lang_smith/watch_page.py`, data from the API's `/watch` endpoints, `backend/lang_smith/watch_data.py`) reads them
back for a chosen period (last hour, 24 hours, 7 or 30 days), with a link to the
project in LangSmith:

- **📊 Overview:** messages, stage runs, errors, typical message time and LLM cost;
  charts of messages and their time per hour or day, and where the time goes per agent.
- **⚙️ Stages:** one tab per stage (Document, Chunking, Embeddings, Vector store, Evals,
  Guardrails, Retrieval): runs, typical and slowest time, errors, a time-per-run chart
  and the last 10 runs with their result and who ran them.
- **🧭 Agents:** typical time per agent, and the average time of each step inside the
  RAG agents (cache, guardrails, search, rerank, LLM answer, ...).
- **🤖 LLM calls:** calls, tokens, cost and typical time per model.
- **🔎 Traces:** the latest 20 messages; pick one to see its timeline (agents, RAG
  steps, LLM calls and stages on one time axis) and open it in LangSmith.

## Deleting the traces

**🗑️ Delete**, next to **↻ Refresh**, deletes all Pipeline Watch data after a
confirmation. LangSmith can't delete single runs, so this deletes the whole project
`LANGSMITH_PROJECT` with every trace in it (all periods, not only the one shown). The page
then shows empty tabs, and the next question or stage creates the project again. Deleting
the chat history on Query/Prompt doesn't touch these traces; this button is how to clear
them. API: `DELETE /watch/runs?confirm=true` (without `confirm=true` it returns 400 and
deletes nothing).
