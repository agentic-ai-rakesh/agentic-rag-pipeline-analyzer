"""
Prompts of the Query/Prompt page, one file per agent or LLM task. Every file has the
same shape: a header (used by, model, inputs, output), SYSTEM, HUMAN and a
ChatPromptTemplate named after the file.

    orchestrator_prompt.py    🧭 orchestrator_agent: intent, pipeline, model
    docs_rag_prompt.py        📄 docs_rag_agent: answer from uploaded files
    urls_rag_prompt.py        🌐 urls_rag_agent: answer from web pages
    ingestion_prompt.py       📥 ingestion_agent: report and starter questions
    fallback_prompt.py        🛟 fallback_agent: reason, rewritten questions, options
    answer_prompt.py          the default answer (no agent prompt); its HUMAN is shared
    query_rewrite_prompt.py   "Understand query with LLM": question -> search words

The model router's prompt is in model_router/prompts/.
"""
