"""
The Query/Prompt agents (LangGraph + LangChain), wired together in orchestrator_agent.py.

Agents (each has NAME, TITLE and run(state); its prompt is in chat/prompts/<name>_prompt.py):
    orchestrator_agent.py   🧭 reads every message: intent, pipeline, agent, model
    docs_rag_agent.py       📄 answers from pipelines built from files (PDF, Word)
    urls_rag_agent.py       🌐 answers from pipelines built from web pages
    ingestion_agent.py      📥 adds a pasted URL or an attached file as a new pipeline
    fallback_agent.py       🛟 takes over when no answer is possible; proposes a retry

Helpers (not agents):
    rag_common.py           runs chat/ask.py for the two RAG agents, with a timeout
    pipelines.py            each pipeline's kind and words, for the orchestrator's choice
"""
