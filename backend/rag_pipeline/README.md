# RAG pipeline: `backend/rag_pipeline/`

The RAG Pipeline Analyzer (`/`) builds a retrieval pipeline step by step, and the
Query/Prompt page (`/ask`) asks the finished pipelines, with or without an LLM.

**document → chunking → embeddings → vector store → evals → guardrails → retrieval**

| Part | Where |
|---|---|
| API | `api/`: `flow.py` (`POST /rag/flow`), `ask.py` (`/rag/ask`, `/rag/indexes`), `chats.py` (`/rag/chats`), `schemas.py` |
| Pages | `frontend/rag_pipeline/analyzer/rag_page.py` (`/`), `frontend/rag_pipeline/chat/ask_page.py` (`/ask`) |
| LLMs | through [`backend/model_router/`](../model_router/README.md) |
| Tracing | through [`backend/lang_smith/`](../lang_smith/README.md) |
| Terminal | `make cli` or `make cli Q="what is RAG?"` |

Contents: [Files](#files) · [RAG Pipeline Analyzer page](#web-ui-rag-page) ·
[Query/Prompt page](#queryprompt-ask) · [Agents](#agents-backendrag_pipelinechatagents-chatprompts-langgraph--langchain) ·
[LLM answers](#llm-answers-ask-query-with-llm) · [Chat history](#chat-history-in-mongodb-backendrag_pipelinechatchat_storepy) ·
[Understand query](#understand-query-with-llm-optional) · [Answer cache](#answer-cache-backendrag_pipelinechatsemantic_cachepy) ·
[API](#api-post-ragflow) · [Chunking](#chunking-methods) · [Embeddings](#embeddings) ·
[Guardrails](#guardrails) · [Settings](#settings-env)

## Files

The code is split by page: `analyzer/` for the RAG Pipeline Analyzer, `chat/` for
Query/Prompt, and `utils/` for what both use. Dependencies go one way:
`chat → analyzer → utils` (Query/Prompt reuses the analyzer's stages to load a saved pipeline).

**`analyzer/`: the RAG Pipeline Analyzer page (`POST /rag/flow`)**

| File | Purpose |
|---|---|
| `session.py` | `FlowSession`: each browser's progress, kept in memory; `STEPS`; `new/get/end_session` |
| `forms.py` | Form field helpers: the forms are JSON, so any UI can draw them |
| `stages/` | One file per stage, each with `ask_<stage>()` (the form) and `run_<stage>()` (the processing): `source.py` (1. Document), `chunking.py` (2), `embedding.py` (3), `vector_store.py` (4), `evals.py` (5), `guardrails.py` (6), `retrieval.py` (7: requery, search, rerank, suggestions, step timings). `__init__.py` has the `ASK` / `RUN` tables |
| `flow.py` | `describe`, `submit`, `auto_run`, `auto_step`, `goto`, `apply_best`; recommendations; saving the finished pipeline |
| `advisor.py` | Recommends each stage's settings from measurements of your document and index |
| `eval_metrics.py` | Test sets, relevance matching, retrieval metrics and the settings comparison (used by `stages/evals.py`) |

**`chat/`: the Query/Prompt page (`POST /rag/ask`, `/rag/chats`)**

| File | Purpose |
|---|---|
| `ask.py` | Answers a question: answer cache, optional LLM query rewrite, retrieval, the LLM answer |
| `saved_pipelines.py` | Lists, loads (cached) and deletes saved pipelines |
| `llm_answer.py` | The LLM tasks: the answer from the chunks, and the query rewrite (prompts in `prompts/`) |
| `semantic_cache.py` | The answer cache (semantic, hybrid, fixed) |
| `chat_store.py` | Chat history in MongoDB |
| `agents/`, `prompts/` | The LangGraph agents (orchestrator, docs/URLs RAG, ingestion, fallback) and the prompts: one file per agent or LLM task (`orchestrator_prompt.py`, `docs_rag_prompt.py`, `urls_rag_prompt.py`, `ingestion_prompt.py`, `fallback_prompt.py`, `answer_prompt.py`, `query_rewrite_prompt.py`), each with a header (used by, model, inputs, output), `SYSTEM`, `HUMAN` and a `ChatPromptTemplate` |

**`utils/`: shared by both pages**

| File | Purpose |
|---|---|
| `loaders.py` | Turns a .pdf, a .docx or a web page (URL) into text |
| `chunks.py` | Reads PDFs with `pdftotext`; the five chunking methods |
| `embd.py` | The five embedding options (TF-IDF and others) |
| `search_modes.py` | BM25 keyword index and the dense / keyword / hybrid ranking (RRF or weighted fusion) |
| `vector_store.py` | Builds, searches, saves and deletes the FAISS index of chunk vectors |
| `retrieve.py` | Search plus reranking and the result guardrails' filters |
| `guardrails.py` | Checks on the question and the results, with five engines (see [Guardrails](#guardrails)) |

`main_rag.py` (package root) loads and checks the settings in `.env` and is the terminal
interface (`make cli`).

**Frontend** (`frontend/rag_pipeline/`), split the same way:

| Folder | Files |
|---|---|
| `analyzer/` | `rag_page.py` (the page), `flow_client.py` (`POST /rag/flow`), `forms.py` (draws the JSON forms), `stages/` (one file per stage, same names as the backend: `show_<stage>(result)`; `__init__.py` has `SHOW`) |
| `chat/` | `ask_page.py` (the page), `chat_client.py` (`/rag/ask`, `/rag/chats`), `rendering.py` (questions, answers, agents, timings), `constants.py`, `styles.py` |
| `utils/` | `rendering.py`: the shared CSS, `chunk_card()`, `display()` |

## Web UI (RAG page)

Open http://localhost:8600. The page is a wizard: each stage shows a form, and
nothing runs until you click its button.

| Step | You choose | You get back |
|---|---|---|
| 1. Document | Upload a .pdf/.docx, paste a URL, pick PDFs in `docs/`, or reuse a **saved index** | Each source's name, words and characters |
| 2. Chunking | Method, size, overlap (or the similarity threshold for `semantic_chunk`) | Chunk count, min/avg/max words, chunks per document, the first chunks |
| 3. Embeddings | Model and its fields (see [Embeddings](#embeddings)) | Vector size, time taken, how sparse the vectors are |
| 4. Vector store | FAISS index type (`flat`, `hnsw`, `ivf`) and its settings; save to disk and the index name | Vectors stored, dimensions, recall@10 against exact search, size, build time, the saved file paths |
| 5. Evals | Which evals to run (none = skip); a test set (typed or saved); what to compare | Chunk statistics, self-retrieval, test-set metrics (hit rate, precision@k, recall@k, MRR, nDCG@k), and a ranked comparison of settings with **Use best settings** |
| 6. Guardrails | Engine and the five checks (see [Guardrails](#guardrails)) | The active checks; the engine is loaded now so the first question is fast |
| 7. Retrieval | Question, search mode (dense, keyword, hybrid) and fusion, top K, min similarity, requery, reranker (and their settings) | The query sent to the retriever, the ranked chunks, the guardrail report, and suggestions |

**Quick start (auto-run).** At step 1, tick **Run all steps with the
recommended values** before **Load document**. The server then runs Chunking,
Embeddings, Vector store, Evals and Guardrails one after another, each with its
⭐ recommended values, and stops at Retrieval for your question. The page runs them
one at a time: a box at the top shows which step is processing (with the time of
each finished one and a **Stop after this step** button), and the right panel's
timing table shows the step as running… and fills in its time before the next
step starts. Those steps are
marked **⚡ auto** in the sidebar and the timing table, and you can still
**Edit** any of them; a step you run yourself loses its ⚡ mark. If a step fails,
auto-run stops there and shows its form. Note that the recommendation saves the
index under a name taken from the source, so auto-running the same URL or file
again replaces that saved index (the closing note says so). In the API, send
`"auto_run": true` in the source step's `params` (the API runs every step in that
one call), or add `stepwise=true` to run only the source and then call
`action=auto_step` once per step, as the page does. Each step in `steps` has `auto`.

- **Left sidebar:** every stage with ✅ done, ▶️ current or ⏳ pending, a one-line
  summary, and an **Edit** button. Edit shows that stage's form again with your
  previous values. Running it again clears the later stages, which then ask
  for input again. **Start over** begins a new flow.
- **Middle:** the results of the finished stages (the latest one open), then
  the current stage's form. At step 7 the highlighted **💬 Your question /
  Prompt** box is always visible; every other setting (search mode, top K, min
  score, requery, reranker, and the recommendation) is in the collapsible
  **⚙️ Retrieval parameters** panel, with a *Using: …* line above it showing
  the current values even when it's collapsed. At step 7 you can ask as many questions as you
  like. Every stage, including a search, runs only when you click its button;
  typing in the question box or pressing Enter doesn't search.
- **Right panel:** the **Product search →** link, the session and progress,
  then **⏱️ Time per step**, then the questions asked so far.

**Time per step** has two columns for every stage:
- **Your input:** from the moment the stage's form is ready to your click. For
  the current stage it shows the time so far. A failed attempt keeps the clock
  running; **Edit** restarts it.
- **Processing:** how long the stage took to run on the server.

The **Total** row adds them up. Retrieval shows the last question, and a note
gives the count and total when there were several. Re-running a stage clears the
times of the stages after it, as with their results. Server work done before a
form appears (such as loading the guardrail engines for their status) is not
counted as your time.

**Recommendations.** Every stage's form opens with a highlighted box: ⭐ the
recommended values for *your* document, the reasons, any warnings, and
**What we measured**. The form starts with the recommended values, the
recommended options are marked ⭐, a field you change away from the
recommendation shows *⭐ Recommended: …*, and **Use recommended values** puts
them back. (Step 1 shows tips, since nothing has been measured yet.)

The recommendations come from `analyzer/advisor.py`: plain rules over measurements,
with no LLM and no third-party service. Each stage measures signals from what
the earlier stages produced, and the first matching rule wins:

| Stage | Signals measured | Rules (in order) |
|---|---|---|
| Chunking | Source type, words, paragraphs and words per paragraph, words per sentence, share of short lines, bullets and heading-like lines | Under 400 words → `sentence_based_chunk` 3/1 · URL or .docx with clean paragraphs (20–250 words, 5+) → `paragraph_chunk` (~150 words per chunk) · other URL → `recursive_chunk` 150/25 · PDF with >45% short lines or >15% bullets (tables, CV, slides) → `recursive_chunk` 120/20 · long prose (>3000 words, 10–35 words per sentence, few headings) → `semantic_chunk` · otherwise `recursive_chunk` sized to ~2 paragraphs, 15% overlap |
| Embeddings | Chunks, words per chunk, share of words with digits, whether sentence-transformers is installed | >15% words with digits (codes, IDs) → `char_ngram_tfidf` · neural model installed and ≤3000 chunks → `sentence_transformer` (all-MiniLM-L6-v2) · ≥300 chunks → `lsa` · otherwise `tfidf` (sublinear TF for chunks over 150 words) |
| Evals | Chunks, short chunks, duplicates | Chunk stats + self-retrieval; sample up to 30; top K 3 (or 5 for 100+ chunks); warns about many short chunks or duplicates |
| Guardrails | PII in the chunks (regex), instruction-like text, source type, documents, chunk size, Presidio ready | PII found → redact those types · an email found and Presidio ready → `presidio` + `PERSON` · several documents → max 2 per document · median chunk under 10 words → chunk filter off · confidence threshold from the similarity noise (below) |
| Vector store | Vectors, dimensions, memory | Up to 10,000 vectors → `flat` · up to 1 million → `hnsw` (M 32, efSearch 64) · more → `ivf` · always save |
| Retrieval | Score of 10-word phrases from your chunks against unrelated chunks (noise), near-duplicate chunks, embedding, eval hit rate, abbreviations | Min score = noise mean + 1 std (0.05–0.4) · >10% near-duplicates → `mmr` · cross-encoder installed and ≤1000 chunks → `cross_encoder` · else `lexical` · the document uses abbreviations → `expand_abbreviations` requery · else exact-word embeddings (tfidf, bag_of_words, lsa) → `spell_fix` · top K 5 for several documents or 200+ chunks |

The confidence threshold is noise mean + 2 std (up to 0.7). The noise is
measured with short phrases rather than whole chunks, because a question
scores lower against a chunk than another chunk does. In the API,
`ask.recommendation` holds `values`, `reasons`, `signals` and `notes`; each
recommended field has `recommended`, and each recommended option has
`"recommended": true`. A `submit` that leaves fields out uses the recommended
values.

**Retrieval options** (none of them call an LLM):

| Requery | What it does to the question |
|---|---|
| `none` | Searches with the question as typed |
| `spell_fix` | Replaces words that aren't in the document with the closest word that is (retreival → retrieval) |
| `expand_abbreviations` | Adds the long form after an abbreviation: `what is genai` → `what is genai (generative ai)`. The abbreviations come from the document ("Retrieval-Augmented Generation (RAG)", where the initials must match) and from a built-in list of common AI terms, used only when the long form occurs in the document. A 2-letter one inside a phrase ("generative ai") is left alone. Other short forms (`gcp`, `exp`) are left to **Understand query with LLM** on the Ask page. When nothing is found, the message names the question's words that aren't in the document. |
| `keyword_expansion` | Searches once, adds the most telling terms from the 3 best chunks (frequent there, rare elsewhere), and searches again |
| `multi_query` | Splits a question with several parts (on *and*, *also*, commas, `;`, `?`), searches each part, and merges the results |

| Reranker | How it orders the candidates |
|---|---|
| `none` | Similarity order from the embedding search |
| `lexical` | Share of the question's words found in the chunk |
| `mmr` | Maximal marginal relevance: relevant but varied chunks; the MMR balance sets relevance (1) against variety (0) |
| `cross_encoder` | A neural model reads the question and each chunk together; most precise, slower |

Above the results, **Query sent to the retriever** shows your question, the
question after guardrails (when PII was masked), and the exact text the
retriever searched after the requery (several, for `multi_query`). When the
requery didn't change the question, it says **unchanged** and why (for
example, requery is `none`, or `spell_fix` found no misspelled words) instead
of repeating the question.

Below the results, **Suggestions** are buttons that re-run the search:
- 🔁 *Other questions:* the spelling-corrected question, the question with
  related terms from the best chunks, or only the words that occur in the
  document.
- ⚙️ *Other settings:* lower the min similarity (no or too few results), use
  `cross_encoder` (scores low or close together), use `mmr` (the results are
  near-duplicates of each other), use `multi_query` (the question has several
  parts), or turn on `lexical` (no reranker).

Each suggestion says why it is offered. When none of the question's words
appear in the document, a note says so instead of suggesting a lower score.

**Vector store (FAISS).** The chunk vectors are L2-normalized and stored in a
FAISS inner-product index, so scores are cosine similarities. Evals and
retrieval search this index.

| Index | How it searches | Use it for |
|---|---|---|
| `flat` (`IndexFlatIP`) | Compares the question with every vector; exact | Up to ~10,000 chunks (recommended here) |
| `hnsw` (`IndexHNSWFlat`) | Walks a graph of neighbours; `M` links per vector, `efSearch` breadth | 10,000 to ~1 million chunks |
| `ivf` (`IndexIVFFlat`) | Searches `nprobe` of `nlist` clusters | Very large sets; needs about 39 × nlist vectors to train, and warns if there are fewer |

The result shows **recall@10**: the share of the exact 10 nearest chunks the
index returns (100% for `flat`). With **Save the index to disk**, it writes
`<name>.faiss` (the index) and `<name>.json` (the chunks, their sources and the
document, chunking, embedding and index settings) to `VECTOR_STORE_DIR`
(default `vector_store/`). A saved index can be loaded with
`faiss.read_index("vector_store/<name>.faiss")`.

**Reusing a saved index.** At step 1, **Saved index** lists the indexes in
`VECTOR_STORE_DIR`. Loading one restores its chunks, vectors and FAISS index,
rebuilds the query embedder from the saved settings (refitting on the same
chunks gives the same vocabulary), marks Chunking, Embeddings and Vector store
as done, and continues at Evals. Indexes saved now also keep the documents'
original text, so Compare settings can re-chunk them; older ones are rebuilt
from their chunks (a note says so).

**Search modes** (step 7):

| Mode | How it ranks | Good for |
|---|---|---|
| `dense` | Embedding similarity (through the FAISS index) | Meaning, with a neural embedding |
| `keyword` | BM25: rare words that occur in the chunk count most, adjusted for chunk length | Exact names, codes, abbreviations |
| `hybrid` | Both lists fused: **RRF** (sum of 1/(k + rank) in each list; no tuning) or **weighted** (alpha × dense + (1 − alpha) × BM25, each scaled to 0–1) | Usually best overall |

In `hybrid`, a chunk qualifies through either side: dense similarity at or
above the min score, or any BM25 match. A result shows its fused score and its
rank in the dense and BM25 lists. The similarity column stays the cosine score,
so confidence means the same in every mode.

**Evals** run without an LLM:
- *Chunk statistics:* sizes, the share of chunks under 20 words, duplicates.
- *Self-retrieval:* takes a 12-word phrase from random chunks and checks that
  search finds the chunk again within the top K (hit rate, and MRR: 1.0 means
  always first).
- *Test set:* your questions with expected answers, one per line as
  `question | expected answer`. A chunk is relevant when it contains the
  expected answer or at least 60% of its content words. Scored with:

  | Metric | Meaning |
  |---|---|
  | Hit rate | Share of questions with a relevant chunk in the top K |
  | Precision@k | Share of the top K that is relevant |
  | Recall@k | Share of all relevant chunks that made the top K |
  | MRR | Average of 1 / rank of the first relevant chunk |
  | nDCG@k | Relevant chunks near the top score more; 1.0 = ideal order |

  Questions with no relevant chunk anywhere are counted as unanswerable (check
  the expected text). Test sets can be saved by name to `EVAL_SETS_DIR`
  (default `eval_sets/`) and picked next time.
- *Compare settings:* runs the test set on every combination of the chunking
  methods, embeddings and search modes you pick (up to 24), rebuilding the
  chunks and vectors for each, and ranks them by nDCG@k, then MRR. The current
  method and embedding keep your settings; the others use their defaults.
  **Use best settings** re-runs chunking, embeddings and the vector store with
  the winner, and its search mode becomes the Retrieval recommendation.

Each finished stage shows **⚙️ Your settings** (the values you selected), and
the right panel lists them all under **⚙️ Your selections**.

Each browser session has its own flow, kept in the API's memory for 2 hours.
Restarting the API ends all flows; the page then starts a new one. Uploaded
files are stored in a temporary folder for the session, not in `docs/`.

The `cross_encoder` reranker and the `sentence_transformer` embedding need
`requirements-cross-encoder.txt` installed.
Without it, the stage shows an error that says what to install.

## Query/Prompt (`/ask`)

Once a pipeline has run all 7 stages, you can ask it questions directly, with
no document, chunking or other setup: open **Query/Prompt →** at the
top right of the main page, or http://localhost:8600/ask.

- **Left sidebar:** the pipelines you can ask:
  - ✅ a saved index whose flow finished all 7 stages: its settings are reused
    (chunking, embedding, vector store, guardrails, search mode, requery,
    reranker, min score);
  - ⚪ a saved index without a finished flow: the recommended settings;
  - 🟢 this browser's current flow, once finished, even if its index wasn't saved.
  - Select a saved pipeline and click the small **🗑️** beside its details to delete it.
    It asks first (*Delete the saved index …? This can't be undone.* **Yes, delete** /
    **Cancel**); Yes removes its `.faiss`, `.json` and `.pipeline.json` files and the
    answers cached for it (chat history is kept). API: `DELETE /rag/indexes/{name}`.
- **Middle: a conversation**, like a chat app. Your questions are on the right, each with a
  **📋** icon that copies it to the clipboard (to edit and ask again),
  and the answers on the left, oldest first. Each answer card shows the LLM
  answer with its notes, and the retrieved chunks in a 📄 expander (open when
  you asked without an LLM), plus a ⏱️ Time per step table. Each question is
  saved to the open session (see *Chat history in MongoDB*).
- **Bottom bar (always visible):** a **⚙️ Parameters** panel, closed by
  default, whose title shows the current values (for example *🤖 Auto routing ·
  Top K 3 · ⚡ Semantic cache 0.92*). Click it to view or change:
  - **Answer with:** **Ask query with LLM** (the selected model, or 🤖 Auto model
    routing, writes an answer from the chunks, citing them as [1], [2]) or **Ask
    without LLM** (retrieval only, as at step 7, with guardrails and requery);
  - **LLM model / router** and **Top K**;
  - **Understand query with LLM:** **Off: normal search** (default), **Only
    when search finds nothing** or **Always: rewrite before searching**;
  - **Answer cache:** **Semantic cache** (default), **Hybrid cache**, **Fixed
    cache** or **No cache**, the match slider for Semantic or Hybrid, the cache
    size and **🗑️ Clear cache**. The panel stays open or closed as you left it.

  Below it is the tall **💬 Your question / Prompt** box: **Enter** sends,
  **Shift+Enter** adds a new line. The LLM is not called when guardrails block
  the question or no chunk passes the min score.
- **Right panel:** the pipeline and settings used, then **⏱️ Time per step**
  for the last question, in the main page's format (Step | Your input |
  Processing, with a Total row). It lists only the steps that ran, in order:
  ✅ Your question, Input guardrails, Requery, Embed question, Search, Rerank,
  Output guardrails, Suggestions (e.g. no Rerank row when the reranker is
  `none`, no guardrail rows when they are off). On a pipeline's first question,
  ⏳ rows show the one-time load: index & embedder, chunks, guardrails setup.
  Below it, **⏱️ Time per question**: each question's **Your
  input** (from the page being ready, or the previous answer, to your click)
  and **Processing** (the search on the server), with a Total row. A
  pipeline's first question also shows a separate **pipeline load (once)** row.

How a pipeline is kept: when a question is asked at step 7 and the index is on
disk (saved, or loaded with **Saved index**), the flow writes
`vector_store/<name>.pipeline.json` beside the index, with every stage's
settings. The Ask page loads the index and those settings once, keeps them in
memory, and reloads only when the files change. The first question to a
pipeline after the API starts is slower (it loads the index, the embedding
model and the guardrails); later ones take well under a second for TF-IDF and
a second or two for a neural model with the cross-encoder.

## Agents (`backend/rag_pipeline/chat/agents/`, `chat/prompts/`): LangGraph + LangChain

Every message on the Query/Prompt page goes through an agent workflow built with
**LangGraph** (`StateGraph`) and **LangChain** (`ChatPromptTemplate` prompts, `prompt |
model` chains over the same LiteLLM models and keys as `backend/model_router/`):

```mermaid
graph TD
    START([message]) --> O[🧭 orchestrator_agent]
    O -->|smalltalk| END([reply])
    O -->|URL or attached file| I[📥 ingestion_agent]
    I -->|added| END
    I -->|and a question was asked| O
    I -->|couldn't read it| F
    O -->|files pipeline| D[📄 docs_rag_agent]
    O -->|web pages pipeline| U[🌐 urls_rag_agent]
    O -->|orchestrator failed| F[🛟 fallback_agent]
    D -->|answer| END
    U -->|answer| END
    D -->|no chunks / blocked / LLM error / timeout / crash| F
    U -->|no chunks / blocked / LLM error / timeout / crash| F
    F --> END
```

| Agent | File | Prompt | Its job |
|---|---|---|---|
| 🧭 Orchestrator (main) | `backend/rag_pipeline/chat/agents/orchestrator_agent.py` | `backend/rag_pipeline/chat/prompts/orchestrator_prompt.py` | Reads every message. Decides the **intent** (a question, or smalltalk it answers itself), the **pipeline** (when you pick 🧭 Auto in the left panel), the **agent** (files → docs agent, web pages → URLs agent) and, in 🤖 Auto model routing, the **model**. One lite-model call (`ORCHESTRATOR_MODEL`) makes all of these decisions and replaces the old separate router call, so auto routing still costs one call. It is called only with "Ask query with LLM" and an Auto choice; otherwise rules decide for free (greetings by pattern, the pipeline by the question's words found in each index, the model by keyword rules). |
| 📄 Docs RAG agent | `backend/rag_pipeline/chat/agents/docs_rag_agent.py` | `backend/rag_pipeline/chat/prompts/docs_rag_prompt.py` | Owns pipelines built from files (PDF, Word). Runs the document pipeline (answer cache, guardrails, requery, hybrid search, rerank, optional LLM query rewrite) and writes the answer with a documents prompt: grounded, cited, partial answers allowed, masked details withheld, list/table text read carefully. |
| 🌐 URLs RAG agent | `backend/rag_pipeline/chat/agents/urls_rag_agent.py` | `backend/rag_pipeline/chat/prompts/urls_rag_prompt.py` | Owns pipelines built from web pages. Same pipeline, with a web prompt: ignores menus and reference markers, gives time-sensitive facts "as of the indexed page". |
| 📥 Ingestion agent | `backend/rag_pipeline/chat/agents/ingestion_agent.py` | `backend/rag_pipeline/chat/prompts/ingestion_prompt.py` | Adds a document from the chat. Paste a URL ("add https://...", or just the URL) or attach a .pdf/.docx with 📎 in the question box. It runs every stage with the recommended settings (document, chunking, embeddings, FAISS vector store saved to disk, evals, guardrails), saves the pipeline settings so it appears as ✅ in the left panel, and reports the pipeline, its settings, **each stage's time** and 3 starter questions (buttons). A URL that is already indexed is reused unless the message says re-index, refresh or update. If the message also asks something ("what does https://... say about hallucinations?"), the orchestrator then sends that question to the matching RAG agent on the new pipeline. The starter questions are written by a lite model (`INGESTION_MODEL`) from the topic words only, never the text; rules write them without an LLM. `POST /rag/ask/upload` takes the file (multipart, `payload` = the JSON body). |
| 🛟 Fallback agent | `backend/rag_pipeline/chat/agents/fallback_agent.py` | `backend/rag_pipeline/chat/prompts/fallback_prompt.py` | Takes over when the user would get no answer: **no chunks** reached the LLM, the guardrails **blocked** the question, every model **failed**, an agent ran past `AGENT_TIMEOUT_SECONDS` (**stuck**), or any agent or the graph **crashed**. It works out the reason and replies politely: what happened, why, 2-3 rewritten questions (buttons: click to ask) and 2-3 options in the app (turn on query understanding, another pipeline or model, Ask without LLM, ...). A lite model (`FALLBACK_MODEL`) writes it with "Ask query with LLM"; rules write it without an LLM, for blocked questions, or if that model fails too. Error details are stripped of credentials first. **Retry, only with your OK:** when a retry could help, the card says it is the fallback agent taking over and proposes its own retry, for example *Shall I try again with the question rewritten as “does he have Google Cloud Platform (GCP) experience?”, Understand query with LLM on, Top K 5?* with **✅ Yes, retry** and **No, show other options**. Nothing runs until you choose: Yes asks the retry (marked 🔁 "Retry by the 🛟 fallback agent, allowed by you", with its changed settings); No shows the rewritten questions and options instead. The offer appears on the latest answer only, a retry never proposes another retry (`"retry": true` in the request), and there is no retry for blocked questions or documents that couldn't be read. Retries per problem: no chunks → its best rewrite, LLM query understanding on, Top K + 2, 🧭 Auto pipeline; model failed → another lite model; timeout → a fast lite model without extra LLM steps; crash or pipeline problem → the same question on 🧭 Auto. |

Shared pieces: `backend/model_router/langchain_model.py` (a LangChain chat model over `model_router.call`, so chains and
cost tracking share one model layer), `backend/rag_pipeline/chat/agents/pipelines.py` (each pipeline's kind and
words, without loading it) and `backend/rag_pipeline/chat/agents/rag_common.py` (runs `chat/ask.py` with the
agent's prompt and a timeout, and turns failures into errors for the fallback agent).

**⏱️ Time per agent:** every answer has a **🧭 Time per agent** table (agent, what it
did, its time, its LLM cost, and a total), and the right panel shows it for the last
message. It is saved with the turn in MongoDB, so reopened sessions show it too.

On the page each answer starts with the routing, for example *🧭 Orchestrator → 📄
Docs RAG agent · My_CV (picked by the orchestrator) · a simple
factual lookup...*. The right panel lists **🧭 Agents** (who did what, how long), and
*Time per step* has **🧭 Orchestrator** and **🛟 Fallback agent** rows. Their LLM cost is
added to the answer's cost. `POST /rag/ask` takes `"pipeline": "auto"` and returns an
`agent` object (`route`, `trace`, `fallback`, `reply`, `error`, `cost`); `GET /rag/ask`
lists the `agents` and their tasks.

Tested: greetings answered directly; CV questions routed to the docs agent and Wikipedia
questions to the URLs agent on 🧭 Auto; "does he know gcp?" → no chunks → fallback
suggests "has he worked with Google Cloud?"; a crash, a timeout and failing models each
give a polite reply with matching options (with the chunks still shown when only the
LLM failed).

## LLM answers (Ask query with LLM)

**Partial answers and protected details.** The answer prompt tells the model
to answer every part of the question it can, never refusing the whole question
because one part is missing:
- a detail the guardrails masked (`<PERSON>`, `<EMAIL_ADDRESS>`, `<PHONE_NUMBER>`,
  ...) is shown as "🔒 withheld for privacy". The model must not rebuild it from
  other clues, and when anything is masked the sources reach the LLM as
  "Document 1, 2, ..." because a file name like `Jane_Doe_CV.pdf` would reveal
  the name;
- a part the chunks don't cover is "not found in the documents".

The answer card adds plain-language notes: **🔒 Protected details** (what was
masked and not sent to the LLM) and **🧩 Partial answer** (the best chunk is below
the confidence threshold). The retrieval warning is now specific too, for example
"Partial match: the best chunk scores 0.26, below the confidence threshold 0.59...".
Links aren't masked unless `URL` is in `PII_ENTITIES`, so add it if links can
identify a person (for example a LinkedIn profile).

On the right, **Time per step** adds **Route model (auto)** and **LLM answer**
rows, and **Time per question** gets a Model column. `POST /rag/ask` takes
`"llm": true` and `"model": "auto"` or a model id; its response then has an
`llm` object (text, model, tier, mode, routed_by, reason, usage, cost,
fallback_from). `GET /rag/ask` also lists the `models`.

## Chat history in MongoDB (`backend/rag_pipeline/chat/chat_store.py`)

Every question on the Ask page is saved, with its answer, the parameters it used
and its timings, in sessions (projects). They use the same `MONGO_URI` as the
products, in their own database `CHAT_DB` (default `rag_pipeline_analyzer`):

| Collection | One document per | Holds |
|---|---|---|
| `chat_sessions` | session (project) | `number`, `name` (default "Session 1", "Session 2", ...; rename it any time), `created_at`, `updated_at`, `turns`, `totals` (input, processing and load seconds, LLM cost), `pipelines`, `last_question` |
| `chat_turns` | question | `session_id`, `turn`, `created_at`, `query`, `params` (pipeline, answer with/without LLM, model, Top K, cache and its threshold, query rewrite), `timing` (input, processing and load seconds, and every step: the *Time per step* rows), `llm` (model, tier, tokens, cost), `cache_hit`, `answer` (the full response: LLM answer, chunks, guardrails, notes) |

**Title bar:** a small **💬 Query/Prompt** title stays frozen at the top while the conversation scrolls, with buttons to the other pages after it.

**Right panel:** it scrolls on its own and stays in view while you scroll the conversation.

**Left panel, 💬 Sessions:** your sessions, the most recently used first, with
their question counts. **➕ New session** starts one; it is saved, as "Session
<n>", when you ask its first question. Click a session to reopen it: every
question comes back with its time and parameters under it, its answer, and a
**⏱️ Time per step** table, and the right panel shows that session's *Time per
question* (all its questions). Rename the
open session in **Session name** with ✏️. Under it are the session's start time
and its total input time, processing time and LLM cost. **🗑️ Delete session**
deletes the open session and all its questions from MongoDB, one session at a
time, after you confirm (it can't be undone). **🗑️ Delete all history** (at the end of
the Sessions list) deletes every session and every question, with their answers and
timings, after a confirmation that says how many will go; a toast then shows what was
deleted, and the next question starts a new Session 1.

If MongoDB is down, questions are still answered: the page says the history
couldn't be saved. API: `GET /rag/chats` (sessions), `POST /rag/chats` (new),
`GET /rag/chats/{id}` (a session with all its turns), `PATCH /rag/chats/{id}`
(`{"name"}` to rename), `DELETE /rag/chats/{id}` (the session and its turns), `DELETE /rag/chats?confirm=true` (the whole history; without `confirm=true` it returns 400 and deletes nothing). `POST /rag/ask` takes `chat_id` (empty = new session),
`input_seconds`, `pipeline_label`, `model_label` and `save_chat` (default true),
and returns `chat` (`saved`, `session`).

## Understand query with LLM (optional)

Normal search only finds the words in your question, plus the AI abbreviations the
requery step knows (`genai`, `llm`, ...). For anything else, such as `gcp`, `exp`, typos
like "hw mny yrs of exprience" or another language, a lite LLM (`QUERY_REWRITE_MODEL`,
default `gemini-lite`) can rewrite the question into the document's words before
searching. It expands abbreviations and slang, fixes spelling, translates, and adds
a synonym or two, without answering or changing what is asked.

| Option | When the LLM is called | Cost |
|---|---|---|
| **Off: normal search** (default) | never; `gcp` or `exp` then find nothing in a CV that says "Google Cloud" and "experience" | free, instant |
| **Only when search finds nothing** | only for questions where no chunk passed the min score; the search then runs again with the rewrite | ~1–2 s and ~$0.0001, only then |
| **Always: rewrite before searching** | every question | ~1–2 s and ~$0.0001 each |

Example: "does he know gcloud?" finds nothing with normal search. With the
fallback, the LLM searched for "gcloud GCP Google Cloud Platform experience
skills..." and the answer came back "Yes. The documents list Google Cloud under
Cloud & DevOps skills [3]".

Only the search uses the rewrite: the answer LLM still gets your original
question. The rewrite sees the question after the guardrails' PII masking, never
the document. The answer card shows **🧠 Query understood by LLM** with the
rewritten search, and *Time per step* adds **First search (found nothing)** and
**LLM query rewrite** rows. API: `POST /rag/ask` takes `query_rewrite` (`off`,
`fallback` or `always`); the response has a `query_rewrite` object.

## Answer cache (`backend/rag_pipeline/chat/semantic_cache.py`)

The Ask page can reuse an earlier answer instead of searching and calling the
LLM again. A reused answer comes back in about 20 ms and costs nothing.
- **Semantic cache** (default): reuse the answer to a question with the same
  meaning. Both questions are embedded with all-MiniLM-L6-v2 and compared by
  cosine similarity; at or above **Semantic match needed** (0.92) the answer is
  reused. "What's his total experience" matched "what is his total
  experience?" at 0.97. A rewording like "how many years of experience does he
  have?" scored 0.78 and ran fresh: a high bar avoids reusing the answer to a
  question that only sounds alike (phone vs email).
- **Hybrid cache:** meaning and keywords together, like hybrid search. The
  meaning bar is lower (**Hybrid match needed**, 0.85), but both questions must
  have the same keywords; question words, pronouns, filler words like
  "tell me" or "list", and plurals or tenses are ignored. On 15 test pairs it
  was right 10 times against Semantic's 8, with no wrong reuse:
  | New question vs cached one | Meaning | Semantic | Hybrid |
  |---|---|---|---|
  | "tell me his total experience" vs "what is his total experience?" | 0.91 | runs again | ⚡ reused |
  | "explain rag" vs "what is rag" | 0.92 | runs again | ⚡ reused |
  | "cloud platforms used by him" vs "which cloud platforms does he use?" | 0.92 | ⚡ reused | ⚡ reused |
  | "which cloud platforms did he use **before**?" vs "...does he use?" | 0.95 | ⚡ reused (wrong) | runs again: keyword "before" differs |
  | "which company does he work for **now**?" vs "...has he worked for?" | 0.87 | runs again | runs again: "now" differs |
  | "skills in **python**" vs "skills in **AI**" | 0.70 | runs again | runs again |

  Neither mode reuses rewordings with different words, such as "how many years
  of experience" vs "total experience" (0.78) or "contact number" vs "phone
  number"; that is the price of never reusing a wrong answer.
- **Fixed cache:** only the same question again (case, spaces and a trailing ?
  ignored).
- **No cache:** always run the question.

An answer is reused only for the same pipeline (re-saving its index starts
afresh), the same settings, with or without LLM, the same model (auto with
auto) and the same Top K. Not cached: blocked questions, answers with no
chunks and LLM errors. Entries are kept in `answer_cache/cache.json` for
`CACHE_TTL_HOURS` (24) and survive restarts.

A reused answer shows a green **⚡ From the answer cache** note: the match, the
question it matched, and the time and cost it saved. *Time per step* then shows
a single **Answer cache · semantic hit 0.97** row; on a miss, the row says how
close the nearest cached question was. *Time per question* marks it **⚡ cache**.
API: `POST /rag/ask` takes `cache` (`semantic`, `hybrid`, `exact` or `none`) and
`cache_threshold`, and its response has a `cache` object; `GET /rag/ask` adds
cache stats, and `DELETE /rag/ask/cache` clears it.

## API: `POST /rag/flow`

A multipart form (so the same call can carry a file) with these fields:

| Field | Meaning |
|---|---|
| `action` | `start`, `submit` (default), `auto_step`, `goto`, `apply_best`, `state` or `end` |
| `session_id` | From the `start` response; required for every other action |
| `step` | The stage to `submit` or `goto`: `source`, `chunking`, `embedding`, `vector_store`, `evals`, `guardrails`, `retrieval` |
| `params` | JSON object with the stage's field values; missing fields use their defaults |
| `file` | The .pdf/.docx file, for `submit` of `source` with `source_type: "upload"` |
| `stepwise` | `true` with `auto_run` at source: run only the source, then use `auto_step` |

- `start`: creates a session and asks for the document.
- `submit`: runs `step`, returns its result and the next stage's form. You can
  only submit the current stage or an earlier one. Re-running an earlier stage
  clears the stages after it. `retrieval` can be submitted again and again.
- `auto_step`: runs the current stage (Chunking to Guardrails) with its ⭐
  recommended values, one stage of auto-run. At Retrieval the `message` says
  auto-run is done; if the stage fails, `auto_stopped` is true and its form is shown.
- `goto`: makes a finished stage current again, to change it.
- `apply_best`: re-runs chunking, embedding and the vector store with the best
  combination from Evals' compare settings.
- `state`: returns the current state without changing it.
- `end`: deletes the session and its files (204).

Every response (except `end`) has the same shape:

| Key | Contents |
|---|---|
| `session_id`, `current_step` | Where the flow is |
| `steps` | Each stage's `name`, `title`, `status` (`done`, `current`, `pending`) and `summary`; once run, also `params` (the values selected), `input_seconds`, `processing_seconds` (last run), `runs`, `total_input_seconds` and `total_processing_seconds` |
| `ask` | The current stage's form: `title`, `description`, `submit_label`, `fields` |
| `ran`, `result` | The stage this call ran, and its result. Each result in `retrieval` also has `search` (`score`, `dense`, `bm25`, `dense_rank`, `bm25_rank`). For `retrieval` this includes `retriever_query` (`question`, `after_guardrails`, `requery_method`, `sent_to_retriever`, `changed`, `note`), `requery`, `results`, `guardrails` and `suggestions` (`queries`: `{query, why}`; `settings`: `{label, params, why}`, where `params` are the fields to change; `notes`) |
| `results` | Every finished stage's result |
| `history` | The last 10 questions |
| `timing` | `waiting_seconds` (how long the current form has been shown), `total_input_seconds`, `total_processing_seconds` |
| `message` | Extra information, if any |

Each item in `ask.fields` tells a UI what to draw: `name`, `label`, `type`
(`select`, `multiselect`, `number`, `slider`, `checkbox`, `text`, `textarea`,
`file`), `default`, `help`, `required`, `options` (`value`, `label`, `help`),
`min`/`max`/`step`, `accept` (file types), `show_if` (show only when another
field has one of these values), `default_by` (the default depends on
another field), `highlight` (the main input; draw it prominently) and `panel`
(group these fields under this title, e.g. in a collapsible section). `frontend/rag_pipeline/analyzer/forms.py` renders forms from this alone; a React form
can do the same.

Errors return 400 with a `detail` message (for example an unsupported file or
a stage that isn't reached yet), and 404 for an unknown or expired session.

```bash
F=localhost:8100/rag/flow
SID=$(curl -s -X POST $F -F action=start | python3 -c 'import sys,json; print(json.load(sys.stdin)["session_id"])')
curl -X POST $F -F session_id=$SID -F step=source -F 'params={"source_type":"upload"}' -F file=@my_notes.pdf
curl -X POST $F -F session_id=$SID -F step=chunking -F 'params={"method":"recursive_chunk","size":120,"overlap":20}'
curl -X POST $F -F session_id=$SID -F step=embedding -F 'params={"embedding":"tfidf"}'
curl -X POST $F -F session_id=$SID -F step=vector_store -F 'params={"index_type":"flat","save":true,"name":"my_notes"}'
curl -X POST $F -F session_id=$SID -F step=evals -F 'params={"checks":["chunk_stats","self_retrieval"]}'
curl -X POST $F -F session_id=$SID -F step=guardrails -F 'params={"engine":"builtin"}'
curl -X POST $F -F session_id=$SID -F step=retrieval -F 'params={"query":"what is RAG?","top_k":3}'
```

From JavaScript:

```js
const form = new FormData();
form.append("session_id", sessionId);
form.append("step", "source");
form.append("params", JSON.stringify({ source_type: "upload" }));
form.append("file", fileInput.files[0]);
const state = await (await fetch("http://localhost:8100/rag/flow", { method: "POST", body: form })).json();
// state.ask.fields describes the next form to show
```

The API allows no cross-origin requests yet. A React app served from another
port will need CORS enabled in `backend/main.py` (FastAPI's `CORSMiddleware`).

## Chunking methods

| Method | Size and overlap count | How it splits |
|---|---|---|
| `fixed_size_chunk` | words | Every N words |
| `sentence_based_chunk` | sentences | Every N sentences |
| `paragraph_chunk` | paragraphs | Every N paragraphs. A paragraph is a block of text between blank lines in the `pdftotext` output. |
| `recursive_chunk` | words | Splits on paragraphs first. Any piece still over N words is split on lines, then sentences, then words. The pieces are then merged back together up to N words. |
| `semantic_chunk` | sentences (maximum) | Keeps adding sentences while each one is similar to the chunk so far. A new chunk starts when the similarity drops below `SEMANTIC_THRESHOLD`, or when the chunk reaches N sentences. Overlap is not used. |

`semantic_chunk` measures similarity with the same TF-IDF vectors used for
retrieval, so it reacts to shared words rather than true meaning, and it can
produce very short chunks. For meaning-based splitting, replace the TF-IDF
vectors in `chunks.py` with a sentence-embedding model (for example
`sentence-transformers`).

In the web UI, the sidebar shows only the fields the selected method uses. The
method set in `.env` starts with the `.env` size and overlap. The other methods
start with suitable defaults of their own.

## Embeddings

| Embedding | How it turns text into a vector | Fields in the UI |
|---|---|---|
| `tfidf` (default) | Counts each word, weighted by how rare it is across chunks | word n-grams, remove stop words, sublinear TF |
| `bag_of_words` | Plain word counts, with no rarity weighting | word n-grams, remove stop words |
| `char_ngram_tfidf` | TF-IDF over pieces of N characters, so it tolerates typos and word forms (retrieve/retrieval) | character n-gram length, sublinear TF |
| `lsa` | TF-IDF compressed into topics with SVD, so related words can match | topics (dimensions), word n-grams, remove stop words, sublinear TF |
| `sentence_transformer` | A pretrained neural model; matches meaning, not just words | pretrained model |

What the fields do:
- **Word n-grams:** `1` uses single words; `1-2` also uses word pairs, such as "machine learning".
- **Remove stop words:** drops common words such as "the" and "is".
- **Sublinear TF:** counts a repeated word as 1 + log(count), so repeating it
  many times matters less.
- **Character n-gram length:** how many characters each piece has.
- **Topics (dimensions):** how many LSA topics to keep. It's capped at the
  number of chunks.

The `sentence_transformer` models are `all-MiniLM-L6-v2` (small and fast),
`all-mpnet-base-v2` (larger, better quality) and `BAAI/bge-small-en-v1.5`. The
first time a model is used, it is downloaded.

`MIN_SCORE` applies to every embedding, but score ranges differ between them.
Neural models give lower cosine scores than TF-IDF, so you may need to lower
`MIN_SCORE` for them. The results' `tfidf_score` field holds the
similarity from whichever embedding is selected.

## Guardrails

Guardrails run before the search (on the question) and after it (on the
chunks). A blocked question is never searched. The response's `guardrails`
field lists every check with its `stage`, `check`, `engine`, `status`
(`pass`, `fixed`, `warn` or `block`) and `detail`.

| # | Check | Stage | What it does |
|---|---|---|---|
| 1 | Question length | input | Blocks questions shorter than `MIN_QUERY_CHARS` or longer than `MAX_QUERY_CHARS` |
| – | Safety screen | input | Blocks prompt-injection phrases ("ignore previous instructions"...) or, with Llama Guard, unsafe questions. Also blocks any `BLOCKED_TERMS`. |
| 2 | PII redaction | input + output | Masks PII as `<EMAIL_ADDRESS>`, `<PHONE_NUMBER>`... in the question before searching, and in the results |
| 3 | Confidence | output | Says "Not covered by the documents" when nothing matches, and "Low confidence" when the best similarity is under `CONFIDENCE_SCORE` or the top results are all about equal |
| 4 | Per-source limit | output | At most `MAX_PER_SOURCE` results from one PDF; the next-best chunks from other PDFs fill the gap |
| 5 | Chunk quality | output | Skips chunks with fewer than `MIN_CHUNK_WORDS` words, or where under `MIN_ALPHA_RATIO` of the characters are letters (page footers, dotted tables of contents) |

Results are also checked for instruction-like text and flagged with a warning
(this matters once an LLM reads them).

### Engines

| Engine | Safety screen | PII detection | Needs |
|---|---|---|---|
| `builtin` (default) | Regex patterns | Regex (+ Luhn check for cards) | nothing |
| `presidio` | Regex patterns | Microsoft Presidio: spaCy NER + recognizers; also finds `PERSON` and `LOCATION` | `presidio-analyzer`, `presidio-anonymizer`, spaCy `en_core_web_md` |
| `nemo_guardrails` | NVIDIA NeMo Guardrails input rail: a Colang flow runs the screening action; only the input rail runs, no LLM is called | Presidio (as NeMo's sensitive-data rail does) | `nemoguardrails` + the Presidio packages |
| `guardrails_ai` | Guardrails AI `Guard` with custom validators `rag/question_length` and `rag/no_prompt_injection` | `rag/redact_pii` validator with `on_fail=fix` | `guardrails-ai` (no Hub token needed) |
| `llama_guard` | Meta Llama Guard 3 (`llama-guard3:1b` via Ollama) classifies the question as safe/unsafe over 14 categories (S1–S14) | Regex | Ollama running, `ollama pull llama-guard3:1b` |

`make install-guardrails` installs all of them. If an engine is missing, the
Guardrails stage marks it "(unavailable)" with the install command, and
running the stage with it returns that message.

Through the API, guardrails are the `guardrails` stage of `POST /rag/flow`, for example:

```bash
curl -X POST localhost:8100/rag/flow -F session_id=$SID -F step=guardrails \
  -F 'params={"engine":"presidio","pii_entities":["EMAIL_ADDRESS","PERSON"]}'
```

## Settings (`.env`)

The `.env` values are the defaults the flow's forms start with; every
stage's form can change them for that session. `PDF_FOLDER`, `PDFTOTEXT_BIN`,
`CROSS_ENCODER_MODEL` and `MAX_PREVIEW_CHARS` (terminal only) are only set
in `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `PDF_FOLDER` | `.` | Folder of PDFs to index (relative to the project folder) |
| `CHUNKING_METHOD` | `fixed_size_chunk` | One of the methods in [Chunking methods](#chunking-methods) |
| `SEMANTIC_THRESHOLD` | `0.1` | `semantic_chunk` only: similarity (0 to 1) below which a new chunk starts |
| `CHUNK_SIZE` | `120` | Chunk size, in the unit the method uses (see below) |
| `CHUNK_OVERLAP` | `30` | Units shared between neighbouring chunks (not used by `semantic_chunk`) |
| `EMBEDDING` | `tfidf` | One of the embeddings in [Embeddings](#embeddings) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model used when `EMBEDDING=sentence_transformer` |
| `TOP_K` | `3` | Number of results returned |
| `MIN_SCORE` | `0.15` | Minimum cosine similarity (0 to 1) for a chunk to be returned |
| `RERANKER` | `lexical` | `lexical` or `cross_encoder` |
| `RERANK_CANDIDATES` | `20` | Chunks passed to the reranker (must be at least `TOP_K`) |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model used when `RERANKER=cross_encoder` |
| `MAX_PREVIEW_CHARS` | `500` | Characters of each chunk shown |
| `PDFTOTEXT_BIN` | `pdftotext` | Path to the `pdftotext` program |
| `API_URL` | `http://localhost:8100` | Where the UI finds the API |
| `VECTOR_STORE_DIR` | `vector_store` | Folder where saved FAISS indexes go (relative to the project folder) |
| `EVAL_SETS_DIR` | `eval_sets` | Folder where saved test sets go |
| `MONGO_URI` | (none) | MongoDB connection string for `product_search/` |
| `MONGO_DB` / `MONGO_COLLECTION` | `product_search` / `products` | Where `product_search/` stores the products |
| `GUARDRAILS_ENABLED` | `true` | Turns all guardrails on or off |
| `GUARDRAIL_ENGINE` | `builtin` | `builtin`, `presidio`, `nemo_guardrails`, `guardrails_ai` or `llama_guard` |
| `MIN_QUERY_CHARS` / `MAX_QUERY_CHARS` | `3` / `500` | Allowed question length |
| `BLOCK_UNSAFE_QUERIES` | `true` | Run the engine's safety screen |
| `BLOCKED_TERMS` | (empty) | Comma-separated words that block a question |
| `REDACT_PII` | `true` | Mask PII in the question and results |
| `PII_ENTITIES` | `EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,IP_ADDRESS,US_SSN` | Types to mask; also `URL`, `PERSON`, `LOCATION` |
| `CONFIDENCE_SCORE` | `0.25` | Best similarity below this gives a low-confidence warning |
| `MAX_PER_SOURCE` | `2` | Max results per PDF (`0` = no limit; the web flow starts at `0`) |
| `MIN_CHUNK_WORDS` | `5` | Shorter chunks are skipped |
| `MIN_ALPHA_RATIO` | `0.5` | Chunks with a lower share of letters are skipped |
| `SPACY_MODEL` | `en_core_web_md` | spaCy model for Presidio |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server for Llama Guard |
| `LLAMA_GUARD_MODEL` | `llama-guard3:1b` | Ollama model name for Llama Guard |
