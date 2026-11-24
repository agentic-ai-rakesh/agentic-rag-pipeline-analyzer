"""
Prompts of the product search agents, one file per agent that calls an LLM (same shape
as rag_pipeline/chat/prompts/: header, SYSTEM, HUMAN, a ChatPromptTemplate named after the file).

    orchestrator_prompt.py   🧭 orchestrator_agent: intent, product types, the agent for 🧭 Auto
    eval_prompt.py           🧪 eval_agent: does each product fit the request?
    llm_search_prompt.py     🤖 llm_agent: picks the best candidates, with a reason each

The keyword, BM25, semantic, hybrid, consensus and fallback agents use no LLM prompt.
"""
