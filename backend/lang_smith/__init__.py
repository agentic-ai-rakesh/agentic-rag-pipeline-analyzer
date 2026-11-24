"""
LangSmith: tracing of both apps and the Pipeline Watch API.

    tracing.py      sends runs to LangSmith (stages, agents, LLM calls)
    watch_data.py   reads them back as rows
    api.py          GET /watch/status, /watch/runs, /watch/trace/{id}
"""
