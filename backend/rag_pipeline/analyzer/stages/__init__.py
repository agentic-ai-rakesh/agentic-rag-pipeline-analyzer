"""
The 7 stages of the RAG Pipeline Analyzer, one file each:

    source.py        1. Document        upload, URL, PDFs in docs/, or a saved index
    chunking.py      2. Chunking        five chunking methods
    embedding.py     3. Embeddings      five embedding options
    vector_store.py  4. Vector store    the FAISS index
    evals.py         5. Evals           chunk stats, self-retrieval, test set, compare settings
    guardrails.py    6. Guardrails      engine and checks
    retrieval.py     7. Retrieval       requery, search, rerank, suggestions

Each has ask_<stage>(session), the form (JSON fields), and run_<stage>(session, params),
the processing. ASK and RUN map a stage name to them (source runs through
source.run_source, which also takes the upload).
"""

from rag_pipeline.analyzer.stages.chunking import ask_chunking, run_chunking
from rag_pipeline.analyzer.stages.embedding import ask_embedding, run_embedding
from rag_pipeline.analyzer.stages.evals import ask_evals, run_evals
from rag_pipeline.analyzer.stages.guardrails import ask_guardrails, run_guardrails
from rag_pipeline.analyzer.stages.retrieval import ask_retrieval, run_retrieval
from rag_pipeline.analyzer.stages.source import ask_source
from rag_pipeline.analyzer.stages.vector_store import ask_vector_store, run_vector_store

ASK = {"source": ask_source, "chunking": ask_chunking, "embedding": ask_embedding,
       "vector_store": ask_vector_store,
       "evals": ask_evals, "guardrails": ask_guardrails, "retrieval": ask_retrieval}
RUN = {"chunking": run_chunking, "embedding": run_embedding, "vector_store": run_vector_store,
       "evals": run_evals,
       "guardrails": run_guardrails, "retrieval": run_retrieval}

DESCRIPTIONS = {
    "source": "Give the document to search: upload a .pdf or .docx file, paste a URL, "
              "or pick PDFs already in docs/.",
    "chunking": "Choose how the text is split into chunks.",
    "embedding": "Choose how each chunk is turned into a vector.",
    "vector_store": "Store the chunk vectors in a FAISS index; evals and retrieval search it.",
    "evals": "Check the index before asking questions. Runs without an LLM.",
    "guardrails": "Choose the checks applied to your questions and to the retrieved chunks.",
    "retrieval": "Ask a question. You can ask as many as you like; "
                 "go back to any stage to change it.",
}
