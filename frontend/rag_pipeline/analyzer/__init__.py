"""
The RAG Pipeline Analyzer page (/).

    rag_page.py      the page: stage list, results, the current form, timings
    flow_client.py   POST /rag/flow
    forms.py         draws the JSON forms the API sends
    stages/          one file per stage (source, chunking, embedding, vector_store,
                     evals, guardrails, retrieval): show_<stage>(result)
"""
