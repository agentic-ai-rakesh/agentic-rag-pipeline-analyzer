# Product search: `backend/product_search/`

A search POC over 200 products in MongoDB: five search techniques run as agents
(in parallel or in sequence), an orchestrator that understands the request, a
consensus, an eval agent and a fallback. Page: `frontend/product_search/product_page.py` (`/product`).

Contents: [Files](#files) · [Setup](#setup) · [Search from the terminal](#search) ·
[The Product page and its agents](#product-page-product-search-agents-poc-parallel-vs-sequential) ·
[API](#api) · [Settings](#settings-env-product-search-section)

## Files

| File | Purpose |
|---|---|
| `seed_products.py` | Generates 200 sample products, writes `products.json`, loads them into MongoDB |
| `products.json` | The generated products (same every run: fixed random seed) |
| `store.py` | MongoDB access and the keyword search (or `products.json`) |
| `search_techniques.py` | Keyword, BM25, semantic (FAISS), hybrid and LLM search |
| `api/` | `routes.py`: `GET /products/categories`, `POST /products/agents` (mounted by `backend/main.py`); `schemas.py` |
| `agents/`, `prompts/` | The product search agents, and the prompts of the three that call an LLM: `orchestrator_prompt.py`, `eval_prompt.py`, `llm_search_prompt.py` (same file shape as the RAG prompts) |
| `sample_query.txt` | 33 sample prompts for the Product page, covering every category |

## Setup

Uses the project's `.venv` (needs `pymongo` and `python-dotenv`).

1. Put your MongoDB login in `MONGO_URI` in the repo root's `.env` (`.env.example`
   shows the lines, in the Keys and Product search sections). The local server requires a login.
2. Load the products (replaces whatever is in the collection):

```bash
make seed-products
# or, from backend/: ../.venv/bin/python -m product_search.seed_products
```

It loads 200 products, 40 per category (Electronics, Clothing, Home & Kitchen,
Sports, Books), always the same (fixed random seed):

- **P001-P100**, the first catalog (`CATALOG`): 5 product types per category, 20
  products per category, 4 of them (20%, picked at random) with `stock` 0. Change
  `OUT_OF_STOCK_SHARE` to change the share.
- **P101-P200**, 100 more (`MORE_CATALOG`): 5 new product types per category, 4
  products each, all in stock with 5 to 250 units:

| Category | New product types |
|---|---|
| Electronics | Wireless Mouse, Mechanical Keyboard, Webcam, Portable SSD, Laptop Bag |
| Clothing | Winter Jacket, Cotton T-Shirt, Yoga Leggings, Baseball Cap, Hiking Boots |
| Home & Kitchen | Toaster, Chef Knife Set, Rice Cooker, Food Storage Set, Insulated Water Bottle |
| Sports | Football, Tennis Racket, Jump Rope, Foam Roller, Swimming Goggles |
| Books | Science Fiction Novel, Mystery Thriller, History Book, Self-Help Book, Photography Guide |

`--more 0` loads only the first 100; `--more 6` makes 6 of each new type.

This creates the database `product_search` with the collection `products`, plus
indexes on `product_id` (unique), `price`, `category` + `price`, and a text index
on title, bullets and tags.

## Search

Run from `backend/` (the import root):

```bash
../.venv/bin/python -m product_search.store "wireless headphones"
../.venv/bin/python -m product_search.store "yoga mat" --max-price 50
../.venv/bin/python -m product_search.store "helmet" --category Sports --min-price 30 --max-price 150
../.venv/bin/python -m product_search.store "headphones" --brand TechNova -k 3
../.venv/bin/python -m product_search.store                 # example searches
../.venv/bin/python -m product_search.store "kettle" --source json   # without MongoDB
```

Price, category and brand filters run as a MongoDB query. The matching products
are ranked by cosine similarity of word counts; anything scoring under
`MIN_SCORE` (0.1) is left out, so a search can return no results.

Each product looks like:

```json
{
  "product_id": "P001",
  "title": "VoltEdge Wireless Headphones",
  "brand": "VoltEdge",
  "category": "Electronics",
  "item_type": "Headphones",
  "price": 109.2,
  "currency": "USD",
  "rating": 4.5,
  "stock": 173,
  "bullets": ["Active noise cancelling", "..."],
  "tags": ["electronics", "headphones", "voltedge"]
}
```

You can also query it in `mongosh`:

```js
use product_search
db.products.find({ category: "Sports", price: { $lte: 50 } })
db.products.find({ $text: { $search: "waterproof" } })
```

## Product page (`/product`): search agents POC (parallel vs sequential)

Every product search goes through its own agent workflow (`backend/product_search/agents/`, LangGraph),
separate from the Query/Prompt agents. `POST /products/agents` runs it.

```mermaid
graph TD
    START([request]) --> O[🧭 product orchestrator: understand + plan]
    O -->|smalltalk / off-topic / not sold| F[🛟 fallback]
    O -->|⚡ parallel: Send to all at once| K[🔤 keyword] & B[📊 bm25] & S[🧠 semantic] & H[⚖️ hybrid] & L[🤖 llm search]
    O -.->|➡️ sequential| K -.-> B -.-> S -.-> H -.-> L
    K & B & S & H & L --> C[🤝 consensus]
    C --> E[🧪 eval: recheck every product]
    E -->|nothing fits| F
    E --> END([results])
    F --> END
```

**Understanding first.** Before any search, the orchestrator decides what the message
is: a **product** request (and which of the store's 50 product types it is about), a
product we **don't sell**, **small talk**, or **off-topic**. Only product requests reach
the search agents; the others go straight to the fallback agent. With an LLM allowed, a
lite model decides (`backend/product_search/prompts/orchestrator_prompt.py`); without one, rules: a
greeting pattern, and the request's meaning similarity to each product type
(`backend/product_search/agents/catalog.py`). Measured on this catalog, real requests score 0.36 or more
against their closest type ("comfy sneakers for jogging" → Running Shoes 0.61) and
off-topic ones 0.24 or less ("car tyres" 0.24, "capital of France" 0.07); the cut-off is
0.33.

**🧪 Eval agent (accuracy).** After the consensus, it rechecks every product any agent
returned: the **limits** by code (price, stock), and the **fit** by a lite LLM judge
(`backend/product_search/prompts/eval_prompt.py`) or, without an LLM, by product type. It keeps only
products that pass, lists what it removed and why, and scores each agent's **precision**
(its products kept ÷ all it returned). If nothing passes, the fallback answers instead of
showing wrong products. Example, "warm clothes for winter": precision keyword 20%, BM25
20%, hybrid 40%, semantic 80%, LLM 100%; the coffee makers keyword found are removed.

**🛟 Fallback agent** covers every case: small talk (a welcome), off-topic (what this
search can do), not sold ("we don't sell car tyres", with the closest types we do sell),
nothing relevant (why, with an example of what was removed), nothing found and errors,
each with example searches built from the store's own product types.

| Agent | File | Job |
|---|---|---|
| 🧭 Product orchestrator | `backend/product_search/agents/orchestrator_agent.py` (+ `backend/product_search/prompts/orchestrator_prompt.py`) | **Understands** the request: reads limits ("under $40", "between 20 and 40", "in stock"), applies them as filters for every agent, and gives the keyword and meaning agents the request without them ("comfy sneakers for jogging under $100" → "comfy sneakers for jogging" + max $100, so "100" can't match cookbooks). **Plans:** 🔀 Compare all → all five agents (four without the LLM); one technique → that agent only; 🧭 Auto → the agent that fits the request, chosen by a lite LLM (brand name → keyword, described need → semantic, limits/conditions → LLM) or by rules without an LLM. **Executes:** ⚡ parallel (LangGraph `Send`: every agent at once) or ➡️ sequential (each agent hands over to the next). |
| 🔤 📊 🧠 ⚖️ 🤖 Search agents | `backend/product_search/agents/keyword_agent.py`, `bm25_agent.py`, `semantic_agent.py`, `hybrid_agent.py`, `llm_agent.py` (shared: `common.py`) | Each runs one technique (below) and records its start and end time. One agent failing never stops the others. |
| 🧪 Eval | `backend/product_search/agents/eval_agent.py` (+ `backend/product_search/prompts/eval_prompt.py`) | Rechecks every returned product (limits by code, fit by an LLM judge or by product type), removes what doesn't fit and scores each agent's precision. |
| 🤝 Consensus | `backend/product_search/agents/consensus_agent.py` | The fan-in: waits for every agent, merges their rankings (reciprocal rank fusion) and counts how many agents found each product. |
| 🛟 Fallback | `backend/product_search/agents/fallback_agent.py` | Answers small talk, off-topic and not-sold requests, and searches where nothing fits: a polite message and tips (closest types, relax a limit, another agent, example searches). Rules, instant; uses the orchestrator's LLM reply when there is one. |

**Parallel vs sequential (the POC):** with 🔀 Compare all, pick **⚡ Parallel**, **➡️
Sequential** or **🆚 Both (benchmark)**. Both runs the search twice, the second with the
LLM model the first one's routing chose. The page shows each run's **⏱️ agents
timeline** (a bar per agent from its start to its end, labelled with its time: overlapping
bars = parallel, a staircase = sequential), its wall time, the agents' own time added up,
and the **speed-up** (agents' time ÷ wall time). The right panel has time per agent and,
for Both, the two wall times side by side.

What it shows: keyword, BM25, semantic and hybrid take milliseconds and the LLM agent
1.5-10 s, so in parallel the wall time is about the LLM's time, and in sequence the sum
of all, which is barely more. The speed-up is about 1× here; it grows with several slow
agents (several LLM calls, remote services). The LLM's reply time also varies from call
to call, so compare the speed-ups rather than two wall times.

### The search techniques

A proof of concept of product search techniques over the 200 products in MongoDB. Every
technique gets the same products (those passing the category and price filters in the
left panel), so only the ranking differs (`backend/product_search/search_techniques.py`).

| Technique | How it ranks | LLM? |
|---|---|---|
| 🔤 Keyword (fixed) | cosine of word counts: only products sharing the request's words | no |
| 📊 BM25 | keyword ranking: rare, specific words count more | no |
| 🧠 Semantic | meaning: sentence-transformers embeddings of every product in a FAISS index; "earphones" finds headphones, "sneakers" finds running shoes | no |
| ⚖️ Hybrid | BM25 + semantic fused by rank (RRF, k=60) | no |
| 🤖 LLM search | **self-query**: code reads hard limits from the request ("under $40", "between 20 and 40", "over 100", "in stock") and applies them as filters; hybrid then finds 20 candidates; an LLM picks the best with a one-line reason each (`backend/product_search/prompts/llm_search_prompt.py`). Model: 🤖 auto routing or a chosen model (`model_router`) | yes |
| 🔀 Compare all (default) | every agent on the same request: a table with 🤝 Consensus first, then one column per agent; LLM search can be left out | optional |

What the comparison shows, on real requests:
- "earphones for the gym", "comfy sneakers for jogging": keyword and BM25 find nothing
  (the products don't use those words); semantic and hybrid find the earbuds and running
  shoes.
- "comfy sneakers for jogging under $100": BM25 also matches cookbooks with "100 recipes",
  a classic keyword trap; LLM search applies max $100 and returns the one pair of running
  shoes under $100.
- "something to keep my coffee hot under $40": only LLM search reasons about it (electric
  kettles at $29 and $33); the others return coffee makers over $100.

Without the LLM every technique answers in milliseconds (the first search builds the
catalog index once). LLM search takes 2-10 s and a fraction of a cent, depending on the
routed model. The keyword thresholds (min match score, confidence) apply to the keyword
technique, whose scores are on that 0-1 scale.

API: the page calls `POST /products/agents` (below), whose search agents run these
techniques; LLM results carry a `reason` and an `llm` object (model, routing, what it
understood, constraints, tokens, cost). With LangSmith tracing on, each technique run is
traced as `product_search:<technique>`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /products/categories` | Categories in MongoDB with product counts |
| `POST /products/agents` | The agent workflow: `query`, optional `category`, `min_price`, `max_price`, `top_k`, `mode` (compare, auto or one technique), `execution` (parallel or sequential), `allow_llm`, `model`; returns each agent's results and times, the consensus, the eval and any fallback. MongoDB errors return 503 with the reason. |

The LLM search agent and the orchestrator call their models through
[`backend/model_router/`](../model_router/README.md); with tracing on, runs go to
LangSmith ([`backend/lang_smith/`](../lang_smith/README.md)).

## Settings (`.env`, Product search section)

| Variable | Default | Meaning |
|---|---|---|
| `MONGO_URI` | (none) | MongoDB connection string (shared with the chat history) |
| `MONGO_DB` / `MONGO_COLLECTION` | `product_search` / `products` | Where the products are |
| `PRODUCT_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Semantic and hybrid search |
| `PRODUCT_SEMANTIC_MIN_SCORE` | `0.2` | Minimum semantic score for a match |
| `PRODUCT_ORCHESTRATOR_MODEL` / `PRODUCT_EVAL_MODEL` | `LLM_ROUTER_MODEL` | Lite models of the orchestrator and the eval judge |
