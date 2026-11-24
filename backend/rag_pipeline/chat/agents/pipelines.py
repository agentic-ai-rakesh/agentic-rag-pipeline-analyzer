"""
What the agents know about the pipelines (indexes) without loading them: their
kind (docs, urls, mixed), documents, and the words their chunks contain. The
words let the orchestrator pick a pipeline without an LLM and let the fallback
agent say which question words the documents don't contain.
"""

import json
import math
import re
import threading
from collections import Counter

from rag_pipeline import analyzer
from rag_pipeline.chat import saved_pipelines
from rag_pipeline.utils import vector_store
from rag_pipeline.utils.embd import tokenize

SESSION = "__session__"  # this browser's flow on the RAG Pipeline Analyzer page
AUTO = "auto"            # let the orchestrator choose

_vocab_cache, _lock = {}, threading.Lock()


def available(session_id=None):
    """[{name, kind, documents, chunks, session}] for the saved pipelines and this flow."""
    found = [{"name": p["name"], "kind": p["kind"], "documents": p["documents"],
              "chunks": p["chunks"], "session": False} for p in saved_pipelines.list_pipelines()]
    if session_id:
        try:
            session = analyzer.get_session(session_id)
        except KeyError:
            session = None
        if session is not None and "retrieval" in session.results:
            docs = [d["name"] for d in session.data["documents"]]
            found.insert(0, {"name": SESSION, "kind": saved_pipelines.pipeline_kind(docs),
                             "documents": docs, "chunks": len(session.data["chunks"]),
                             "session": True})
    return found


def vocabulary(pipeline, session_id=None):
    """Counter: word -> number of chunks containing it (cached per index file)."""
    if pipeline == SESSION:
        chunks = analyzer.get_session(session_id).data["chunks"]
        key = None
    else:
        path = vector_store.VECTOR_STORE_DIR / f"{vector_store.safe_name(pipeline)}.json"
        key = (pipeline, path.stat().st_mtime)
        with _lock:
            if key in _vocab_cache:
                return _vocab_cache[key]
        chunks = json.loads(path.read_text()).get("chunks", [])
    counts = Counter()
    for chunk in chunks:
        counts.update(set(tokenize(chunk)))
    if key:
        with _lock:
            _vocab_cache[key] = counts
    return counts


def match_score(question, pipeline, session_id=None):
    """How well a question's words match a pipeline's chunks (0 = no shared word)."""
    vocab = vocabulary(pipeline, session_id)
    return sum(math.log1p(vocab[w]) for w in set(tokenize(question)) if w in vocab)


def missing_words(question, pipeline, session_id=None):
    vocab = vocabulary(pipeline, session_id)
    return [w for w in dict.fromkeys(tokenize(question)) if w not in vocab]


def topic_words(pipeline, session_id=None, count=25):
    """Words found in several chunks (one-off words such as names are left out)."""
    vocab = vocabulary(pipeline, session_id)
    words = [w for w, n in vocab.most_common() if n >= 2 and len(w) >= 4 and re.fullmatch(r"[a-z]+", w)]
    return words[:count]
