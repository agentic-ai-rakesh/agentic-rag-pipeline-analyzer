"""
The product search agents (LangGraph), wired together in orchestrator_agent.py.

Agents (each has NAME, TITLE and run(state)):
    orchestrator_agent.py   🧭 understands the request, plans, runs agents in parallel or in sequence
    keyword_agent.py        🔤 keyword search
    bm25_agent.py           📊 BM25 search
    semantic_agent.py       🧠 semantic search (FAISS)
    hybrid_agent.py         ⚖️ hybrid search (BM25 + semantic)
    llm_agent.py            🤖 LLM search (self-query + LLM re-ranking; model_router)
    consensus_agent.py      🤝 merges the agents' rankings (reciprocal rank fusion)
    eval_agent.py           🧪 rechecks every product: limits by code, fit by an LLM judge
    fallback_agent.py       🛟 small talk, off-topic, not sold, nothing fits, errors

Prompts: product_search/prompts/ (orchestrator, eval, and the LLM search technique).

Helpers (not agents):
    common.py               runs one search technique as an agent, with its timing
    catalog.py              the store's product types, for the orchestrator's understanding
"""
