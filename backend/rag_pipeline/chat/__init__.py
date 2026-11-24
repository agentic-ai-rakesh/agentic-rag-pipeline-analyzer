"""
The Query/Prompt page (/ask, POST /rag/ask, /rag/chats): questions to finished pipelines.

    ask.py               the answer: cache, query rewrite, retrieval, LLM answer
    saved_pipelines.py   list, load and delete saved pipelines
    llm_answer.py        the LLM prompts (answer, query rewrite)
    semantic_cache.py    the answer cache
    chat_store.py        chat history in MongoDB
    agents/, prompts/    the LangGraph agents and their prompts
"""
