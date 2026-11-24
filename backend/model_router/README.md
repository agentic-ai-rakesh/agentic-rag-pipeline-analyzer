# Model router: `backend/model_router/`

The LLM layer of both apps: the RAG answers and query rewrite (`rag_pipeline/chat/llm_answer.py`),
the Query/Prompt agents, and the product LLM search, orchestrator and eval agent.

| File | Purpose |
|---|---|
| `models.json` | The models: id, name, family, lite/large tier, provider, prices, `"reasoning"` |
| `registry.py` | `load_models()`, `list_models()` (which are usable: key set, Ollama model pulled), `get_model()` |
| `client.py` | `call()`: one LLM call through LiteLLM, returns text, tokens, cost, time; traced in LangSmith. `warm_up()` |
| `router.py` | `route()`: a model id, or `"auto"` (router model, then rules); `decision_for()`; `FALLBACK_ORDER` |
| `langchain_model.py` | `RouterChatModel` / `chat_model()`: a LangChain chat model over `call()`, for the agents' chains |
| `parsing.py`, `errors.py` | `parse_json()` for JSON replies, `LLMError` |
| `prompting.py` | `prompt_messages(template, **values)`: a prompt template → the messages `call()` takes |
| `prompts/router_prompt.py` | The auto-routing prompt |

Use it as `import model_router` (everything above is re-exported by `__init__.py`).

## Models and routing

The models are in `backend/model_router/models.json`: four families, each in a **lite** tier
(fast, cheap: lookups, definitions) and a **large** tier (reasoning:
why/how, comparisons, analysis, multi-part questions).

| Family | Lite | Large |
|---|---|---|
| ChatGPT | GPT-5.4 nano | GPT-5.4 |
| Claude | Haiku 5.5 | Sonnet 5.5 |
| Gemini | 3.5 Flash-Lite | 2.5 Pro |
| Llama | 3.2 3B on local Ollama (free, slow on CPU) | 4 Maverick |

Every call goes through **LiteLLM**, so all providers share one API (answer,
token usage, cost). The cloud models go through OpenRouter with one key,
`OPENROUTER_API_KEY` in `.env` (the same key as `ubuntu_sys_help` and
`smart_interview`). A model whose key is missing, or whose Ollama model isn't
pulled, is marked ⛔ in the list.

**Auto model routing:** the router model (`LLM_ROUTER_MODEL`, default
`gemini-lite`) gets the question and the list of usable models with their
descriptions, and replies with a model id and a one-line reason. It is told to
pick the cheapest model that can answer well. If the router fails or picks a
model that can't be used, rules decide: reasoning words (why, how does,
compare, explain, analyse, pros and cons, code, ...), more than 25 words or
several questions → a large model, otherwise a lite one. In auto mode, if the
chosen model errors, the next usable model of the same tier answers, and the
answer card says so.

**Reasoning models:** Gemini 2.5 Pro and GPT-5.4 think before they answer, and the
thinking counts against the token limit; too small a limit returned an empty answer
(this also affected Query/Prompt answers routed to Gemini 2.5 Pro). Models marked
`"reasoning": true` in `models.json` now get at least `LLM_REASONING_MIN_TOKENS`
(4000) and `LLM_REASONING_EFFORT` (low), and an empty answer is treated as a failure, so
the next model or the fallback agent takes over.

## Settings (`.env`, Model router section)

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | (none) | One key for the cloud models |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama (Llama lite) |
| `LLM_ROUTER_MODEL` | `gemini-lite` | Model that decides in auto routing |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.2` / `800` | Defaults per call |
| `LLM_TIMEOUT_SECONDS` / `LLM_LOCAL_TIMEOUT_SECONDS` | `60` / `180` | Cloud / local timeouts |
| `LLM_REASONING_MIN_TOKENS` / `LLM_REASONING_EFFORT` | `4000` / `low` | For models marked `"reasoning": true` |
