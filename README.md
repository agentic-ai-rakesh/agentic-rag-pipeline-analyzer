# Agentic RAG Pipeline Analyzer

## Summary

```
PDF / .docx / URL → load → chunk (5 methods) → embed (TF-IDF … sentence-transformers) → FAISS index
   → evals → guardrails → question → LangGraph agents → cache → requery → dense/BM25/hybrid search
   → rerank → guardrails → top K chunks → routed LLM (LiteLLM) → answer with [n] citations
   (no answer possible → fallback agent: reason, rewritten questions, retry)
```

- **[RAG pipeline](#rag-pipeline-step-by-step):** build it stage by stage with ⭐
  recommended settings measured from your document. Every parameter can be set: chunk
  method, size and overlap, embedding model, FAISS index type, top K, min score, search
  mode, fusion, requery and reranker. Retrieval runs locally with no API key.
- **[Generation](#8-prompt-building-and-generation-chatllm_answerpy-chatprompts):** the
  answer comes only from the retrieved chunks and cites `[1]`, `[2]`. Temperature (0.2),
  max tokens (800) and timeouts are set in `.env`. If PII was masked, sources are
  replaced with aliases.
- **[Guardrails](#6-guardrails-utilsguardrailspy):** length limits, blocked terms,
  prompt injection, PII masking, confidence, a per-source limit and chunk quality, with
  five engines (built-in, Presidio, NeMo Guardrails, Guardrails AI, Llama Guard).
- **[Conversation page](#conversation-page-queryprompt-ask):** a chat over any saved
  pipeline, with or without an LLM. You can pick the model or 🤖 Auto, Top K, the answer
  cache and the LLM query rewrite, and attach a file or paste a URL to add a document.
  Sessions are kept in MongoDB. Earlier turns are shown again but are not sent to the LLM.
- **[Model routing](#model-routing-backendmodel_router):** 8 models (ChatGPT, Claude,
  Gemini and Llama, in lite and large tiers) through OpenRouter or a local Ollama. You
  pick one, or auto picks the cheapest model that can answer well. Rules decide when the
  router can't. If a model fails, the next one of its tier takes over.
- **[Agent flow](#agent-working-flow-backendrag_pipelinechatagents-langgraph):** a
  LangGraph graph: 🧭 orchestrator → 📄 docs RAG, 🌐 URLs RAG or 📥 ingestion. A failure
  goes to the 🛟 fallback agent, which explains it and offers a retry you can allow.
- **[Observability](#observability):** LangSmith traces of every stage, agent and LLM
  call, a 📈 Pipeline Watch dashboard, time per step and per agent, and tokens and cost
  per answer and per session.
- **[Fallbacks](#fallbacks-and-error-handling):** clear errors for bad settings or files,
  a missing key, no match, a blocked question, timeouts and MongoDB being down. Keys and
  passwords are removed from error text.
- **[Storage](#answer-cache-chatsemantic_cachepy):**
  - the FAISS index, chunks and pipeline settings in `vector_store/`
  - the answer cache (exact, semantic or hybrid) in `answer_cache/`
  - eval test sets in `eval_sets/`
  - chat history and products in MongoDB
  - traces in LangSmith
- **[Tests](#tests):** 97 pytest tests, **97 passed**, with a mocked LLM and mocked
  embeddings. They need no API key, network or database. [Latest results](#latest-results).
- **Tech stack:** Python 3.10+ · LangGraph · LangChain · LiteLLM · FastAPI · Streamlit ·
  FAISS · numpy · sentence-transformers (optional) · MongoDB · LangSmith · pytest.

Also in the repo: **product search**, with five search techniques as agents over 200
products in MongoDB, plus an orchestrator, consensus, eval and fallback
([backend/product_search/README.md](backend/product_search/README.md)).

## Description

The repo holds two apps, with a FastAPI **backend** and a Streamlit **frontend**:

| App | Pages | Docs |
|---|---|---|
| **RAG pipeline**: build a retrieval pipeline step by step (document → chunking → embeddings → vector store → evals → guardrails → retrieval), then ask it through LangGraph agents, with or without an LLM | `/` RAG Pipeline Analyzer, `/ask` Query/Prompt | [backend/rag_pipeline/README.md](backend/rag_pipeline/README.md) |
| **Product search**: five search techniques as agents over 200 products in MongoDB, run in parallel or in sequence, with an orchestrator, consensus, eval and fallback | `/product` | [backend/product_search/README.md](backend/product_search/README.md) |
| **LangSmith**: traces of both apps and the Pipeline Watch dashboard | `/watch` | [backend/lang_smith/README.md](backend/lang_smith/README.md) |
| **Model router** (shared): LLMs through LiteLLM, lite and large tiers, auto routing | | [backend/model_router/README.md](backend/model_router/README.md) |

You can use it three ways:

- **Web UI:** `frontend/app.py` (Streamlit), with the four pages above.
- **API:** `backend/main.py` (FastAPI), with docs at http://localhost:8100/docs.
- **Terminal:** `make cli`, a one-shot RAG search over the PDFs in `PDF_FOLDER`, with the `.env` settings.

## How it works

### App flow

**Build a pipeline** (the RAG Pipeline Analyzer page, `POST /rag/flow`):

- You upload a .pdf or .docx, paste a URL, pick PDFs in `docs/`, or reuse a saved index.
- Each stage shows a form pre-filled with a ⭐ recommendation measured from your
  document. **Run all steps with the recommended values** does the rest in one click.
- **Chunking** splits the text, and **Embeddings** turns each chunk into a vector.
- **Vector store** builds a FAISS index and saves it to `vector_store/`.
- **Evals** scores retrieval quality and can compare settings. **Use best settings**
  re-runs with the winner.
- **Guardrails** picks the engine and the checks for questions and results.
- **Retrieval** answers your first question. When the index was saved, it also saves all
  stage settings, so the pipeline appears on the Query/Prompt page.

**Ask a question** (the Query/Prompt page, `POST /rag/ask`):

- The **orchestrator agent** reads the message.
  - A greeting gets a direct reply.
  - A URL or an attached file goes to the **ingestion agent**, which builds a new
    pipeline with the recommended values and then answers any question in the message.
  - Otherwise it picks the pipeline (the one you chose, or 🧭 Auto) and the RAG agent:
    docs or URLs. In 🤖 Auto routing it also picks the model, in the same single LLM call.
- The **RAG agent** runs `chat/ask.py`, with a timeout:
  - It checks the answer cache. A hit returns the earlier answer at once.
  - Input guardrails block unsafe questions and mask PII in the question.
  - It can requery: fix spelling, expand abbreviations, split the question, or use an
    optional LLM rewrite.
  - It embeds the question and runs a dense, BM25 or hybrid search over FAISS, then
    reranks.
  - Output guardrails filter, redact and rate the confidence, and the top K chunks are
    returned.
  - With **Ask query with LLM**, the routed model writes the answer from those chunks
    and cites them as `[1]`, `[2]`.
- The **fallback agent** steps in when nothing could be answered. That happens when no
  chunk passed, the question was blocked, the LLM failed, the agent timed out or
  something crashed. It explains why, suggests rewritten questions, and can offer a retry.
- The answer, its steps, timings and cost are saved in the MongoDB chat history (when
  `MONGO_URI` is set) and traced in LangSmith (when tracing is on).

### Diagram

```
                 ┌──────────── RAG Pipeline Analyzer (POST /rag/flow), once per document ────────────┐
 .pdf / .docx /  │  1 Document   2 Chunking   3 Embeddings   4 Vector store   5 Evals   6 Guardrails   │
 URL / docs/     │  loaders.py → chunks.py  →  embd.py     →  FAISS index   →  metrics →  engine setup  │
 ───────────────►│  (pdftotext,  (5 methods)   (TF-IDF…)     saved to vector_store/<name>.faiss/.json   │
                 └───────────────────────────────────────────────────────┬───────────────────────────┘
                                                                         │ 7 Retrieval (first question)
                                                                         ▼ writes <name>.pipeline.json
 Question ──► POST /rag/ask ──► orchestrator agent ──► docs / URLs RAG agent ──► chat/ask.py:
 (Query/Prompt page)            (intent, pipeline,                               answer cache lookup
                                 model; URL or file                              input guardrails (block / mask PII)
                                 → ingestion agent)                              requery (optional LLM rewrite)
                                                                                 embed question → search (dense/BM25/hybrid)
                                                                                 rerank → output guardrails → top K chunks
                                                                                 [llm=true] route model → LLM answer with [n] citations
                                                     no chunks / blocked / LLM error / timeout
                                                     ──► fallback agent: reason, rewritten questions, options
```

Each stage is described in detail in the next section.

## RAG pipeline, step by step

Every stage has a form on the RAG Pipeline Analyzer page and a `params` object in
`POST /rag/flow` with the same names. **Default** is the value the form starts with
before the ⭐ recommendation is applied (`analyzer/advisor.py`). The recommendation
replaces the default with values measured from your document, and **Use recommended
values** brings them back. The `.env` values in brackets are the terminal CLI's settings
and the forms' starting values.

### 1. Document (loading): `analyzer/stages/source.py`, `utils/loaders.py`

| Parameter | Default | Options | Effect |
|---|---|---|---|
| `source_type` | `upload` | `upload`, `url`, `library`, `saved_index` | Where the text comes from. `saved_index` reuses a FAISS index and skips to Evals. |
| `file` | none | .pdf or .docx, up to 50 MB | Upload. PDFs go through `pdftotext -layout`, and .docx files are read from Word XML with no extra package. |
| `url` | none | `http(s)://…` | An HTML page (scripts, nav and footer dropped), or a link to a .pdf or .docx, up to 25 MB |
| `library_files` | none | PDFs in `PDF_FOLDER` | Several documents in one pipeline |
| `saved_index` | the latest one | files in `VECTOR_STORE_DIR` | Loads the chunks, vectors and settings |
| `auto_run` | off | on or off | Runs stages 2 to 6 with the ⭐ values and stops at Retrieval |

A scanned PDF with no text layer is rejected, because it needs OCR first.

### 2. Chunking: `utils/chunks.py`

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `method` | `fixed_size_chunk` (`CHUNKING_METHOD`) | the five methods below | How the text is split |
| `size` | per method (`CHUNK_SIZE`=120 for the `.env` method) | 1–5000, in the method's unit | Bigger chunks hold more context but give less precise matches |
| `overlap` | per method (`CHUNK_OVERLAP`=30) | 0 to size−1 (not for semantic) | Repeats text across chunk borders, so an answer is not cut in half |
| `threshold` | 0.1 (`SEMANTIC_THRESHOLD`) | 0–1 (semantic only) | Higher values make more, smaller topic chunks |

| Method | Unit | Default size / overlap | How it splits |
|---|---|---|---|
| `fixed_size_chunk` | words | 120 / 30 | Every N words |
| `sentence_based_chunk` | sentences | 5 / 1 | Every N sentences |
| `paragraph_chunk` | paragraphs | 2 / 0 | Blocks between blank lines |
| `recursive_chunk` | words | 120 / 20 | Paragraphs → lines → sentences → words until each piece fits, then merged up to N words |
| `semantic_chunk` | sentences | 10 / – | Adds sentences while their TF-IDF similarity to the chunk stays at or above the threshold |

### 3. Embeddings: `utils/embd.py`

| Parameter | Default | Range | Used by | Effect |
|---|---|---|---|---|
| `embedding` | `tfidf` (`EMBEDDING`) | `tfidf`, `bag_of_words`, `char_ngram_tfidf`, `lsa`, `sentence_transformer` | | Exact words, word counts, typo-tolerant character n-grams, topics (SVD), or meaning (a neural model) |
| `model_name` | `all-MiniLM-L6-v2` (`EMBEDDING_MODEL`) | `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, `BAAI/bge-small-en-v1.5` | sentence_transformer | Downloaded on first use. Needs `requirements-cross-encoder.txt`. |
| `dimensions` | 100 | 2–500 (capped at the chunk count) | lsa | The number of topics |
| `char_n` | 4 | 2–6 | char_ngram_tfidf | The n-gram length |
| `ngram_max` | 1 | 1, 2, 3 | tfidf, bag_of_words, lsa | Also index word pairs or triples |
| `stop_words` | on | on or off | tfidf, bag_of_words, lsa | Drop "the", "is" and similar words |
| `sublinear_tf` | off | on or off | tfidf, char_ngram_tfidf, lsa | 1 + log(count), so repeated words count less |

All vectors are L2-normalized, so the dot product is cosine similarity.

### 4. Vector store: `utils/vector_store.py` (FAISS)

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `index_type` | `flat` | `flat` (exact), `hnsw` (graph), `ivf` (clusters) | `flat` is exact and suits up to about 10k chunks. `hnsw` and `ivf` are approximate and faster on large sets. |
| `hnsw_m` | 32 | 4–128 | More links per vector give better recall and use more memory |
| `ef_search` | 64 | 8–1024 | A wider search gives better recall and runs slower |
| `nlist` | √(vectors) | 1 to the vector count | The number of IVF clusters |
| `nprobe` | nlist/2 (≤16) or nlist/4 | 1 to nlist | IVF clusters searched per query |
| `save` | on | on or off | Writes `<name>.faiss` and `<name>.json` to `VECTOR_STORE_DIR`. It is needed for the Query/Prompt page. |
| `name` | from the source name | text | The index name. The same name replaces the old index. |

The result reports recall@10 against exact search, the size in bytes and the build time.

### 5. Evals: `analyzer/stages/evals.py`, `analyzer/eval_metrics.py`

| Parameter | Default | Options | Effect |
|---|---|---|---|
| `checks` | `chunk_stats`, `self_retrieval` | plus `test_set` and `compare_settings`; empty skips the stage | Which evals run |
| `sample_size` | 20 | 1–500 | Chunks sampled for self-retrieval (can a phrase from a chunk find that chunk again?) |
| `eval_k` | 3 | 1–50 | The K in hit rate, precision@k, recall@k, MRR and nDCG@k |
| `test_set_source`, `questions`, `save_as` | new | typed (`question \| expected answer` per line) or saved in `EVAL_SETS_DIR` | Your own test set |
| `eval_search_mode` | `hybrid` | dense, keyword, hybrid | The search used to score the test set |
| `compare_chunking`, `compare_embeddings`, `compare_search_modes` | current + 2 methods, current + tfidf, dense + hybrid | multiselect | Grid of settings ranked on the test set. **Use best settings** re-runs stages 2 to 4 with the winner. |

### 6. Guardrails: `utils/guardrails.py`

| Parameter | Default (`.env`) | Range | Effect |
|---|---|---|---|
| `enabled` | on (`GUARDRAILS_ENABLED`) | on or off | Turns all checks on or off |
| `engine` | `builtin` (`GUARDRAIL_ENGINE`) | `builtin` (regex), `presidio`, `nemo_guardrails`, `guardrails_ai`, `llama_guard` | Who screens and redacts. The others need `make install-guardrails`. |
| `check_length`, `min_query_chars`, `max_query_chars` | on, 3, 500 | 0–10000 | Blocks questions that are too short or too long |
| `block_unsafe` | on (`BLOCK_UNSAFE_QUERIES`) | on or off | Blocks prompt-injection or jailbreak phrases (and Llama Guard categories) |
| `blocked_terms` | empty (`BLOCKED_TERMS`) | comma-separated words | Blocks questions that contain them |
| `redact_pii`, `pii_entities` | on, email, phone, card, IP, SSN | plus `URL`, `PERSON`, `LOCATION` (the last two need Presidio or NeMo) | Masks PII in the question and in the results as `<EMAIL_ADDRESS>` |
| `check_confidence`, `confidence_score` | on, 0.25 | 0–1 | Below this best similarity, the answer is labelled a partial match |
| `max_per_source` | 0 (form) / 2 (`.env`) | 0–100 (0 = no limit) | At most N results per document |
| `min_chunk_words`, `min_alpha_ratio` | 5, 0.5 | 0–1000, 0–1 | Skips footers, lone headings and symbol-heavy chunks |

Retrieved chunks with instruction-like text are always flagged, not dropped.

### 7. Retrieval: `analyzer/stages/retrieval.py`, `utils/retrieve.py`, `utils/search_modes.py`

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `query` | – | 3–500 characters (guardrails) | The question |
| `search_mode` | `dense` | `dense` (cosine), `keyword` (BM25, k1 1.5, b 0.75), `hybrid` (both) | Use keyword for names, codes and abbreviations. Hybrid is usually best overall. |
| `fusion` | `rrf` | `rrf`, `weighted` (hybrid only) | Combines the rankings by position (RRF) or by scaled score |
| `rrf_k` | 60 | 1–500 | Larger values even out the weight of the top and lower positions |
| `alpha` | 0.5 | 0–1 (weighted only) | 1 = vectors only, 0 = BM25 only |
| `top_k` | 3 (`TOP_K`) | 1–50 | Chunks returned, and sent to the LLM |
| `min_score` | 0.15 (`MIN_SCORE`) | 0–1 | Chunks below this cosine are dropped. Neural embeddings score lower than TF-IDF. |
| `requery` | `none` | `spell_fix`, `expand_abbreviations`, `keyword_expansion`, `multi_query` | Rewrites the question before searching. `multi_query` searches each part and merges the results. |
| `expansion_terms` | 3 | 1–10 (keyword_expansion) | Terms taken from the best chunks and added to the question |
| `reranker` | `lexical` (`RERANKER`) | `none`, `lexical`, `mmr`, `cross_encoder` | Reorders the candidates: by question-word coverage, by relevance and variety, or with a neural cross-encoder (`CROSS_ENCODER_MODEL`, most precise, slower) |
| `mmr_lambda` | 0.7 | 0–1 (mmr) | 1 = relevance only, 0 = variety only |
| `rerank_candidates` | 20 (`RERANK_CANDIDATES`) | 1–200 | How many search hits the reranker sees |

Before reranking, the search drops duplicate texts and low-quality chunks. After
reranking, the guardrails apply the per-source limit, PII redaction, injection flags and
the confidence check. The result shows each chunk's similarity, its BM25 score and rank,
the reranker score, its source and any masking, plus **suggestions** (rewritten
questions and settings to try) and the time per step.

### 8. Prompt building and generation: `chat/llm_answer.py`, `chat/prompts/`

| Item | Value | Where it is set |
|---|---|---|
| Context | The top K chunks as `[n] (source: name)` blocks, after PII masking | `llm_answer.answer()` |
| Prompt | `docs_rag_prompt.py` (files), `urls_rag_prompt.py` (web pages) or `answer_prompt.py` (default): answer only from the context, cite `[1]`, `[2]`, write "not found in the documents" for missing parts and "🔒 withheld for privacy" for masked ones | `chat/prompts/` |
| Notes added | "Masked for privacy: …" and "Retrieval confidence is low…" | from the guardrails |
| Source aliasing | When anything was masked, sources become "Document 1, 2…", so a file name cannot leak the masked value | `llm_answer.answer()` |
| Temperature | 0.2 | `LLM_TEMPERATURE` |
| Max tokens | 800 (reasoning models: at least 4000, effort `low`) | `LLM_MAX_TOKENS`, `LLM_REASONING_MIN_TOKENS`, `LLM_REASONING_EFFORT` |
| Timeout | 60 s cloud, 180 s local Ollama | `LLM_TIMEOUT_SECONDS`, `LLM_LOCAL_TIMEOUT_SECONDS` |
| Helper calls | Router 120 tokens, query rewrite 150, orchestrator 250 and fallback 400, all JSON at temperature 0 | in code |

The LLM is called only when `llm` is on, the question was not blocked and at least one
chunk passed. Each question is answered on its own: earlier turns of the conversation
are stored and shown, but they are **not** sent to the LLM. The app has no conversation
memory.

### Answer cache: `chat/semantic_cache.py`

| Parameter | Default (`.env`) | Options | Effect |
|---|---|---|---|
| `cache` | `semantic` (`ANSWER_CACHE_MODE`) | `none`, `exact` (same question, ignoring case and spaces), `semantic` (same meaning), `hybrid` (meaning and the same keywords) | Reuses an earlier answer instantly and for free |
| `cache_threshold` | 0.92 semantic / 0.85 hybrid | 0.5–1 | How alike two questions must be |
| TTL, size, model | 24 h, 1000 entries, `all-MiniLM-L6-v2` | `CACHE_TTL_HOURS`, `ANSWER_CACHE_MAX_ENTRIES`, `SEMANTIC_CACHE_MODEL` | The cache is scoped to the pipeline, its settings, the LLM choice, the model, the rewrite mode and the agent |

## Conversation page (Query/Prompt, `/ask`)

`frontend/rag_pipeline/chat/ask_page.py` talks to `GET/POST /rag/ask` and `/rag/chats`.

**What you see and can do:**

- **Left panel, Sessions** (chat history in MongoDB):
  - **➕ New session**, a list of past sessions (open one to see all its questions and
    answers again), rename ✏️, **🗑️ Delete session** and **🗑️ Delete all history**,
    each with a confirmation.
  - Each session shows its total input time, processing time and LLM cost.
  - Without `MONGO_URI`, the page shows "Chat history is off" and still answers.
- **Left panel, Pipelines:**
  - 🧭 **Auto** (the orchestrator picks), this browser's finished flow, or any saved
    index. Saved indexes are marked ✅ when all 7 stages were done.
  - 🗑️ deletes a saved index.
- **Middle, the conversation:** the questions and answers as a chat, oldest first. Each
  answer shows:
  - the routing line, for example *🧭 Orchestrator → 📄 Docs RAG agent · index · reason*
  - the LLM answer with its `[n]` citations, the model, its tier, tokens and cost
  - privacy notices (🔒 masked details) and partial-match notices (🧩)
  - the retrieved chunks, with source, similarity and rerank scores
  - ⚡ cache hit or 🧠 query rewrite notes
  - ↻ suggested questions (click to ask)
  - the fallback agent's reply, with an option to allow its retry
  - folded **🧭 Time per agent** and **⏱️ Time per step** tables
- **Bottom, ⚙️ Parameters:**
  - **Answer with**: *Ask query with LLM* or *Ask without LLM*
  - **LLM model / router**: 🤖 Auto, or one model. Models that can't be used are marked ⛔.
  - **Top K** (1–50)
  - **Answer cache** mode and match threshold
  - **Understand query with LLM**: off, only when search finds nothing, or always
  - the cache stats, with **🗑️ Clear cache**
- **Question box:** Enter sends and Shift+Enter adds a line, up to 500 characters.
  📎 attach a .pdf or .docx, or paste a URL, to add it as a new pipeline (ingestion agent).
- **Right panel:** the last answer's agents, timings and the questions so far.

**How a message flows through the backend:** the page sends `POST /rag/ask`, or
`POST /rag/ask/upload` with a file. Then:

1. `api/ask.py` hands the message to `orchestrator_agent.run()`, which runs the
   LangGraph graph (next sections).
2. The RAG agent runs `chat/ask.py`: cache, guardrails, requery, search, rerank and the
   LLM answer.
3. The answer comes back with `results`, `llm`, `agent` (route, trace, fallback),
   `step_timings` and `cache`.
4. With `save_chat` on (the default), the turn is saved to MongoDB (`chat/chat_store.py`).
   The answer is returned even if saving fails.

## Model routing: `backend/model_router/`

**Available models** (`models.json`; add or change models there):

| id | Model | Tier | Provider |
|---|---|---|---|
| `chatgpt-lite` / `chatgpt-large` | GPT-5.4 nano / GPT-5.4 (reasoning) | lite / large | OpenRouter |
| `claude-lite` / `claude-large` | Claude Haiku 5.5 / Sonnet 5.5 | lite / large | OpenRouter |
| `gemini-lite` / `gemini-large` | Gemini 3.5 Flash-Lite / 2.5 Pro (reasoning) | lite / large | OpenRouter |
| `llama-lite` / `llama-large` | Llama 3.2 3B / Llama 4 Maverick | lite / large | local Ollama / OpenRouter |

A model counts as usable when its key (`OPENROUTER_API_KEY`) is set, or, for Ollama,
when the model is pulled at `OLLAMA_URL`. `GET /rag/ask` lists every model with
`available` and, if it is not, `why`.

**How a model is chosen:**

- **Manual:** you pick a model id. If it is not usable, the call fails with the reason,
  and the fallback agent suggests another model.
- **Auto (🤖):**
  - The orchestrator agent's single LLM call (`ORCHESTRATOR_MODEL`, a lite model) reads
    the question and the list of usable models. It picks the cheapest model that can
    answer well (lite for lookups, large for reasoning) and gives a reason.
  - Product search does the same through `model_router.route()` with `LLM_ROUTER_MODEL`.
- **Rules** (`route_by_rules`) decide when no router model is usable, or when its reply
  fails or names an unusable model:
  - A large model for questions with reasoning words (why, how does, compare, explain,
    design…), more than 25 words, or several parts.
  - A lite model otherwise.

**Fallbacks:**

- In auto mode, if the chosen model fails or returns an empty answer, `llm_answer.answer()`
  tries the next usable model of the same tier (`FALLBACK_ORDER`):
  - lite: `gemini-lite` → `chatgpt-lite` → `claude-lite` → `llama-lite`
  - large: `claude-large` → `chatgpt-large` → `gemini-large` → `llama-large`
- If every model fails, the fallback agent takes over.

**Other LLM tasks**, each with its own model setting: query rewrite
(`QUERY_REWRITE_MODEL`), fallback replies (`FALLBACK_MODEL`) and the ingestion agent's
starter questions (`INGESTION_MODEL`). All default to `gemini-lite`.

## Agent working flow: `backend/rag_pipeline/chat/agents/` (LangGraph)

The agents are nodes of one LangGraph `StateGraph`. Each node is a Python function that
reads and updates a shared state: `request`, `route`, `result`, `error`, `fallback`,
`ingest` and `trace`. They do not use LLM tool calling. The LLM is used only for
decisions and text: routing, answers, fallback replies and starter questions.

```
START → orchestrator ─┬─ smalltalk ───────────────────────────────────────→ END (direct reply)
                      ├─ URL or file → ingestion ─┬─ added, no question ──→ END
                      │                           ├─ added + question ──→ orchestrator (again)
                      │                           └─ failed ──→ fallback → END
                      ├─ files pipeline → docs_rag ─┬─ answered ──→ END
                      ├─ web pipeline  → urls_rag ──┤
                      │                             └─ no chunks / blocked / LLM error /
                      │                                timeout / crash ──→ fallback → END
                      └─ orchestrator error ──────────────────────────────→ fallback → END
```

- **🧭 Orchestrator** (`orchestrator_agent.py`) is the entry for every message.
  - A URL or an attached file goes to ingestion (by rules).
  - Otherwise it decides the **intent** (rag or smalltalk), the **pipeline** (when
    🧭 Auto is picked) and, in auto routing, the **model**. One LLM call makes all of
    these decisions, and only when there is something to decide with an LLM.
  - Without an LLM, rules decide: greetings by pattern, the pipeline that shares the
    most rare words with the question, and the routing rules.
  - The agent follows the pipeline's kind: files → docs RAG, web pages → URLs RAG,
    mixed → docs RAG.
- **📥 Ingestion** (`ingestion_agent.py`) reuses an already-indexed URL, unless you ask
  to refresh it.
  - Otherwise it runs the whole flow headlessly with the ⭐ recommended values and saves
    the index and its settings.
  - It returns three starter questions.
  - If the message also asked a question, the graph **loops back once** to the
    orchestrator on the new pipeline.
- **📄 Docs RAG / 🌐 URLs RAG** (`docs_rag_agent.py`, `urls_rag_agent.py`,
  `rag_common.py`) run `chat/ask.py` with their own prompt, in a worker thread with
  `AGENT_TIMEOUT_SECONDS` (240 s).
- **🛟 Fallback** (`fallback_agent.py`) runs on `no_context`, `blocked`, `llm_error`,
  `timeout`, `agent_error`, `pipeline_error` or `ingest_error`.
  - It explains what happened and why, suggests 2–3 rewritten questions and 2–3 options
    in the app, and proposes one **retry plan**. For example, the rewritten question with
    the LLM query rewrite on, Top K + 2 and 🧭 Auto pipeline, or another model after an
    LLM error.
  - The retry runs only if you allow it (`retry: true`), and a retry never proposes
    another retry.
  - A lite LLM writes the reply when `llm` is on; otherwise rules write it. A blocked
    question always gets a rules-written reply.
- Each node appends to `trace` (agent, action, detail, seconds, cost). The page shows it
  as *Time per agent*, and the agents' time and LLM cost are added to the answer's totals.

## Observability

| Feature | What is recorded | Where you see it | How to turn it on |
|---|---|---|---|
| **Tracing (LangSmith)** | `stage:<name>` for each analyzer stage (settings, summary, time). `query_prompt` for each message, with the LangGraph agents as child runs. `rag_ask` with every step. `llm:<model id>` for each LLM call, with messages, answer, tokens and cost. Uploaded file bytes are never traced. | The LangSmith project, and the **📈 Pipeline Watch** page (`/watch`) | `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`. Without a key, every span is a no-op. |
| **Pipeline Watch dashboard** | Built from the traces. 📊 Overview (messages, stage runs, errors, time and LLM cost over the period, time per agent). ⚙️ Stages (runs, typical and slowest time). 🧭 Agents. 🤖 LLM calls (calls, tokens, cost and time per model). 🔎 Traces (the timeline of one message). | `/watch`, or `GET /watch/status`, `/watch/runs?hours=24`, `/watch/trace/{id}` | Needs tracing on. `DELETE /watch/runs?confirm=true` clears the project. |
| **Latency and timing** | Analyzer: *Your input* and *Processing* seconds per stage, with a total. Ask: `step_timings` (cache lookup, input guardrails, requery, embed question, search, rerank, output guardrails, suggestions, route model, LLM answer, agents), `load_steps`, `processing_seconds`, `load_seconds`. | The **⏱️ Time per step** and **🧭 Time per agent** tables on both pages, the session totals in the left panel, and the API responses | Always on |
| **Tokens and cost** | Each LLM call reports prompt and completion tokens. The cost is OpenRouter's reported charge, else LiteLLM's price list (0 for Ollama). Router, orchestrator and fallback costs are added in. | The answer card (`llm.usage`, `llm.cost`, `agent.cost`), the session totals, and the Pipeline Watch LLM calls tab | Always on |
| **Retrieval quality** | Evals: hit rate, precision@k, recall@k, MRR, nDCG@k, self-retrieval and recall@10 of the FAISS index. The guardrail report on every answer: each check's status and the confidence. | The Evals and Vector store results, and `guardrails.checks` in every answer | Run the Evals stage |
| **Error reporting** | API errors as HTTP codes with a readable `detail` (400 bad input, 404 not found, 413 too large, 422 validation, 503 MongoDB). Agent failures as `agent.error` and the fallback reply. LLM failures in `llm.error`. Keys and passwords are stripped from error text. | The page (error boxes and fallback replies), the API responses, and LangSmith run status | Always on |
| **Logging** | The `agent` logger (Python `logging`) writes a warning when the orchestrator LLM fails, and an error with the traceback when an agent or the graph crashes. The indexing code also prints progress lines ("Loading …") to stdout. | The API's console (uvicorn output) | No setup: there is no log file, log level setting or JSON logging |

Not in the app: Langfuse, Prometheus or OpenTelemetry metrics, and alerting.

## Fallbacks and error handling

- **Bad settings.** `main_rag.py` validates the `.env` values at import, for example
  `CHUNK_OVERLAP must be at least zero and less than CHUNK_SIZE.`
- **Bad sources.** Unsupported files, broken .docx files, unreadable or scanned PDFs and
  failed downloads raise a `LoaderError`, and the flow returns it as a 400 with the reason.
- **No match.** When no chunk passes the min score, the result says "Not covered by the
  document", lists the question words the document lacks and suggests rewrites. The LLM
  is not called.
- **Blocked question.** The search is skipped, and the LLM is never called.
- **Missing key or model.** A model without its key or Ollama model is listed as
  unavailable, with the reason. Calling it raises `LLMError` (for example
  `OPENROUTER_API_KEY is not set`), and the retrieved chunks are still returned. In auto
  mode, the next usable model of the same tier is tried. An empty reply counts as a failure.
- **Agent failures.** No chunks, a blocked question, an LLM error, a timeout after
  `AGENT_TIMEOUT_SECONDS` or a crash all hand over to the **fallback agent**. It explains
  the problem politely and proposes rewritten questions, options and a retry. A lite LLM
  writes the reply when `llm` is on; otherwise rules write it. Error text is cleared of
  keys and passwords first (`utils/redact.py`).
- **Missing optional packages.** If FAISS, sentence-transformers or a guardrail engine is
  missing, the error says how to install it.
- **MongoDB problems.** If MongoDB is not configured or not reachable, the API returns a
  503. `POST /rag/ask` still returns the answer even when the chat history cannot be saved.
- **Tracing off.** With LangSmith tracing off, every span is a no-op.

## Project structure

The repo has a **backend** (FastAPI) and a **frontend** (Streamlit). Each has the two
apps, **rag_pipeline** and **product_search**, plus **lang_smith**. Shared code sits in
`model_router/` (the LLMs) and `utils/` (config, MongoDB, helpers). The frontend talks to
the backend only through the API.

```
rag/
├── backend/                         FastAPI; backend/ is the import root
│   ├── main.py                      the app: mounts the routers, /health
│   ├── model_router/                models.json, registry.py, client.py (call), router.py (route),
│   │                                langchain_model.py, parsing.py, errors.py (LLMError), prompts/
│   ├── lang_smith/                  tracing.py, watch_data.py, api.py (/watch/...)
│   ├── utils/                       config.py (repo root, .env, data paths), mongo.py,
│   │                                api_errors.py (KeyError → 404, ValueError → 400, MongoDB → 503), redact.py
│   ├── rag_pipeline/
│   │   ├── api/                     flow.py (/rag/flow), ask.py (/rag/ask, /rag/indexes), chats.py, schemas.py
│   │   ├── analyzer/                session, forms, flow, advisor, eval_metrics
│   │   │   └── stages/              source, chunking, embedding, vector_store, evals, guardrails, retrieval
│   │   ├── chat/                    ask.py, saved_pipelines.py, llm_answer.py, semantic_cache.py,
│   │   │                            chat_store.py, agents/ (LangGraph), prompts/
│   │   ├── utils/                   loaders, chunks, embd, search_modes, vector_store, retrieve, guardrails
│   │   └── main_rag.py              .env settings and their checks; the terminal interface (make cli)
│   └── product_search/              api/, store.py, seed_products.py, search_techniques.py, agents/, prompts/
├── frontend/                        Streamlit: app.py, utils/, rag_pipeline/, lang_smith/, product_search/
├── tests/                           pytest suite (mocked LLM and embeddings, temp data folders)
├── docs/                            your PDFs for PDF_FOLDER (git-ignored)
├── vector_store/, answer_cache/     created at run time (git-ignored)
├── .env.example                     every setting with placeholders; copy to .env
├── Makefile, pytest.ini, requirements.txt, requirements-dev.txt,
│   requirements-cross-encoder.txt, requirements-guardrails.txt
```

## Setup (Ubuntu)

```bash
git clone https://github.com/agentic-ai-rakesh/agentic-rag-pipeline-analyzer.git
cd agentic-rag-pipeline-analyzer
```

You need Python 3.10 or newer. `make install` uses `python3.10`; to change it, run
`make install PYTHON=python3.11`.

```bash
sudo apt install poppler-utils
```

This provides `pdftotext`, which the PDF loader uses.

```bash
make install
```

This creates `.venv`, installs `requirements.txt` and copies `.env.example` to `.env`.

```bash
make install-guardrails
```

This step is optional. It adds sentence-transformers, Presidio with spaCy, NeMo
Guardrails, Guardrails AI and Llama Guard (through Ollama).

Then edit `.env`:

- For LLM answers, set `OPENROUTER_API_KEY`. Retrieval works without it.
- Set `MONGO_URI` for chat history and product search.
- Optionally set `LANGSMITH_API_KEY` for the Pipeline Watch page.
- Put your PDFs in `PDF_FOLDER` (`docs/`).

For the neural embedding and the cross-encoder reranker only, run
`.venv/bin/pip install -r requirements-cross-encoder.txt`.

## Settings (`.env`)

All settings live in one `.env` at the repo root, which is git-ignored. `.env.example`
lists every one in sections, with defaults or placeholders. Never commit real keys.
Relative data paths are taken from the repo root (`backend/utils/config.py`).

| Section | Variables (default in `.env.example`) |
|---|---|
| Frontend | `API_URL` (`http://localhost:8100`) |
| Keys and services | `OPENROUTER_API_KEY` (empty), `OLLAMA_URL` (`http://localhost:11434`), `MONGO_URI` (`mongodb://USERNAME:PASSWORD@localhost:27017/?authSource=admin`), `LANGSMITH_TRACING` (`true`, active only with a key), `LANGSMITH_API_KEY` (empty), `LANGSMITH_PROJECT` (`rag-pipeline-analyzer`) |
| Data folders | `PDF_FOLDER` (`docs`), `VECTOR_STORE_DIR` (`vector_store`), `EVAL_SETS_DIR` (`eval_sets`), `ANSWER_CACHE_DIR` (`answer_cache`) |
| Model router | `LLM_ROUTER_MODEL` (`gemini-lite`), `LLM_TEMPERATURE` (0.2), `LLM_MAX_TOKENS` (800), `LLM_TIMEOUT_SECONDS` (60), `LLM_LOCAL_TIMEOUT_SECONDS` (180), `LLM_REASONING_MIN_TOKENS` (4000), `LLM_REASONING_EFFORT` (`low`) |
| Chunking, embedding, retrieval | `CHUNKING_METHOD` (`fixed_size_chunk`), `CHUNK_SIZE` (120), `CHUNK_OVERLAP` (30), `SEMANTIC_THRESHOLD` (0.1), `EMBEDDING` (`tfidf`), `EMBEDDING_MODEL` (`sentence-transformers/all-MiniLM-L6-v2`), `TOP_K` (3), `MIN_SCORE` (0.15), `RERANKER` (`lexical`), `RERANK_CANDIDATES` (20), `CROSS_ENCODER_MODEL` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), `MAX_PREVIEW_CHARS` (500), `PDFTOTEXT_BIN` (`pdftotext`) |
| Guardrails | `GUARDRAILS_ENABLED` (`true`), `GUARDRAIL_ENGINE` (`builtin`), `MIN_QUERY_CHARS` (3), `MAX_QUERY_CHARS` (500), `BLOCK_UNSAFE_QUERIES` (`true`), `BLOCKED_TERMS` (empty), `REDACT_PII` (`true`), `PII_ENTITIES` (`EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IP_ADDRESS,US_SSN`), `CONFIDENCE_SCORE` (0.25), `MAX_PER_SOURCE` (2), `MIN_CHUNK_WORDS` (5), `MIN_ALPHA_RATIO` (0.5), `SPACY_MODEL` (`en_core_web_md`), `LLAMA_GUARD_MODEL` (`llama-guard3:1b`) |
| Ask page | `ANSWER_CACHE_MODE` (`semantic`), `SEMANTIC_CACHE_THRESHOLD` (0.92), `HYBRID_CACHE_THRESHOLD` (0.85), `SEMANTIC_CACHE_MODEL` (`sentence-transformers/all-MiniLM-L6-v2`), `CACHE_TTL_HOURS` (24), `ANSWER_CACHE_MAX_ENTRIES` (1000), `QUERY_REWRITE_MODEL` (`gemini-lite`), `CHAT_DB` (`rag_pipeline_analyzer`) |
| Agents | `ORCHESTRATOR_MODEL`, `FALLBACK_MODEL`, `INGESTION_MODEL` (all `gemini-lite`), `AGENT_TIMEOUT_SECONDS` (240) |
| Product search | `MONGO_DB` (`product_search`), `MONGO_COLLECTION` (`products`), `PRODUCT_EMBEDDING_MODEL` (`sentence-transformers/all-MiniLM-L6-v2`), `PRODUCT_SEMANTIC_MIN_SCORE` (0.2), `PRODUCT_ORCHESTRATOR_MODEL`, `PRODUCT_EVAL_MODEL` (`gemini-lite`) |

The chunking and retrieval values are the CLI's settings and the UI forms' starting
values. In the UI, the ⭐ recommendation replaces any field you leave empty.

## Run

| Command | What it does |
|---|---|
| `make run` | Starts the API and the UI together. Ctrl+C stops both. |
| `make api` | Starts only the API at http://localhost:8100 (docs at `/docs`), with auto-reload. |
| `make ui` | Starts only the UI at http://localhost:8600. Start the API first. |
| `make cli` | Starts the interactive terminal version over `PDF_FOLDER` (type `exit` to quit). |
| `make cli Q="what is RAG?"` | Runs one question in the terminal. |
| `make seed-products` | Loads the 200 sample products into MongoDB. |
| `make test` | Installs `requirements-dev.txt` and runs the tests. |
| `make help` | Lists the commands. |

Without make, run these from the repo root:

- API: `.venv/bin/python -m uvicorn main:app --app-dir backend`
- UI: `.venv/bin/python -m streamlit run frontend/app.py`

To use other ports, run `make run API_PORT=9000 UI_PORT=9501`. If you change the API
port, also set `API_URL` in `.env`.

## API

Docs: http://localhost:8100/docs

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, the 7 steps, the PDFs in `PDF_FOLDER` and the status of each guardrail engine |
| `POST /rag/flow` | The pipeline one stage at a time (multipart form). `action` is `start`, `state`, `submit` (with `step`, `params` as JSON and `file`), `auto_step`, `goto`, `apply_best` or `end`. Details: [backend/rag_pipeline/README.md](backend/rag_pipeline/README.md#api-post-ragflow) |
| `GET /rag/ask` | The saved pipelines (`completed` = all 7 stages done), the models (`available`, or `why` not), the agents, the router model and cache stats |
| `POST /rag/ask` | A question, through the orchestrator agent. The JSON body has `query` and either `pipeline` (a saved index name, or `"auto"`) or `session_id` (a finished flow). Optional fields: `top_k`, `llm`, `model` (`"auto"` or a model id), `cache`, `cache_threshold`, `query_rewrite` (`off`/`fallback`/`always`), `save_chat`, `chat_id`, `retry`. It returns the ranked `results`, `guardrails`, `message`, `llm` (answer, model, tokens, cost, or `error`), `agent` (route, trace, fallback), `cache`, `settings`, `step_timings`, `processing_seconds` and `load_seconds` |
| `POST /rag/ask/upload` | Like `POST /rag/ask`, with a .pdf or .docx attached. The ingestion agent adds it as a pipeline first |
| `DELETE /rag/ask/cache` | Clears the answer cache |
| `DELETE /rag/indexes/{name}` | Deletes a saved index and the answers cached for it |
| `GET/POST/PATCH/DELETE /rag/chats...` | The chat history in MongoDB. `DELETE /rag/chats?confirm=true` deletes all of it |
| `GET /products/categories`, `POST /products/agents` | Product search. See [backend/product_search/README.md](backend/product_search/README.md#api) |
| `GET /watch/status`, `/watch/runs`, `/watch/trace/{id}`, `DELETE /watch/runs?confirm=true` | Pipeline Watch data from LangSmith |

## Tests

```bash
make test
```

To run pytest directly:

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests need no API keys, MongoDB, Ollama, LangSmith or network. `tests/conftest.py`
does three things:

- It points every data folder at a temp directory, so your `vector_store/` and
  `answer_cache/` stay untouched.
- It replaces LiteLLM with a fake.
- It uses offline embedders: TF-IDF, a mocked keyword embedder, and mocked
  sentence-transformers and cross-encoder models.

| File | Tests | Covers |
|---|---|---|
| `test_ingestion_chunking.py` | 14 | .docx, PDF and URL loader errors, HTML to text, and the five chunkers (size, overlap, empty text) |
| `test_retrieval.py` | 26 | The embedders, FAISS build, search, save, load and delete, dense, keyword and hybrid search, the four rerankers, no-match and empty queries, min score, duplicates, quality and per-source filters |
| `test_guardrails.py` | 8 | Length, injection and blocked-term blocks, PII masking, confidence labels |
| `test_llm_answer.py` | 17 | The answer from retrieved chunks with a mocked LLM and mocked embeddings, citations and source aliasing, the auto-mode fallback, missing-key errors, routing rules, the query rewrite |
| `test_config.py` | 12 | Invalid `.env` values, a missing PDF folder, data paths, and placeholders in `.env.example` |
| `test_api.py` | 20 | `/health`, the full `/rag/flow` on an uploaded .docx, `/rag/ask` with and without a mocked LLM, missing key, no match and blocked question (fallback agent), and the 400, 404, 422 and 503 errors |

### Latest results

2026-11-24, Python 3.10.12, Ubuntu: **97 passed, 0 failed** (about 15 s).

The run used a fresh copy of the repo (no `.venv`, `.env` or caches), a new venv,
`pip install -r requirements.txt -r requirements-dev.txt`, and networking turned off
(`unshare -rn`). In the same fresh copy, with `requirements.txt` alone, the API (`uvicorn main:app
--app-dir backend`) answered `GET /health` and `GET /rag/ask`, and the Streamlit UI
(`streamlit run frontend/app.py`) served its page.
