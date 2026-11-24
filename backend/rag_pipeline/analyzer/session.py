"""
Sessions of the RAG Pipeline Analyzer: each browser's progress through the 7 stages,
kept in memory (lost when the API restarts).

    source → chunking → embedding → vector_store → evals → guardrails → retrieval
"""

import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from dataclasses import field




STEPS = [
    ("source", "Document"),
    ("chunking", "Chunking"),
    ("embedding", "Embeddings"),
    ("vector_store", "Vector store"),
    ("evals", "Evals"),
    ("guardrails", "Guardrails"),
    ("retrieval", "Retrieval"),
]
STEP_NAMES = [name for name, _ in STEPS]
STEP_TITLES = dict(STEPS)

# Data each stage produces; re-running a stage clears what later stages built on it.
STEP_DATA = {
    # best_settings (from Compare settings) belongs to the documents, so applying it
    # (which re-runs chunking) keeps it.
    "source": ["documents", "profiles", "best_settings"],
    "chunking": ["chunks", "sources", "vocabulary", "chunk_index", "abbreviations", "bm25"],
    "embedding": ["embedder", "vectors", "score_thresholds"],
    "vector_store": ["index"],
    "evals": [],
    "guardrails": ["guard"],
    "retrieval": [],
}

SESSION_TTL_SECONDS = 2 * 60 * 60
MAX_SESSIONS = 50
PREVIEW_CHARS = 700


class FlowError(ValueError):
    """A problem with the user's input or source; the message is shown to them."""


@dataclass
class FlowSession:
    id: str
    folder: str
    current: int = 0  # index into STEPS of the stage waiting for input
    params: dict = field(default_factory=dict)  # stage -> last submitted params
    results: dict = field(default_factory=dict)  # stage -> result shown to the user
    summaries: dict = field(default_factory=dict)  # stage -> one-line summary
    data: dict = field(default_factory=dict)  # documents, chunks, embedder, vectors, guard
    history: list = field(default_factory=list)  # past retrieval questions
    asked_at: dict = field(default_factory=dict)  # stage -> when its form was shown
    timings: dict = field(default_factory=dict)  # stage -> input and processing seconds
    auto_steps: set = field(default_factory=set)  # stages last run by auto-run, not by the user
    updated: float = field(default_factory=time.time)


# ---------------------------------------------------------------- session store

_sessions = {}
_lock = threading.Lock()


def _cleanup():
    now = time.time()
    expired = [s for s in _sessions.values() if now - s.updated > SESSION_TTL_SECONDS]
    oldest = sorted(_sessions.values(), key=lambda s: s.updated)
    expired += oldest[: max(0, len(_sessions) - MAX_SESSIONS + 1)]
    for session in expired:
        _sessions.pop(session.id, None)
        shutil.rmtree(session.folder, ignore_errors=True)


def new_session():
    with _lock:
        _cleanup()
        session = FlowSession(id=uuid.uuid4().hex, folder=tempfile.mkdtemp(prefix="rag_flow_"))
        _sessions[session.id] = session
        return session


def get_session(session_id):
    with _lock:
        session = _sessions.get(session_id or "")
    if session is None:
        raise KeyError("Unknown or expired session. Start a new flow.")
    session.updated = time.time()
    return session


def end_session(session_id):
    with _lock:
        session = _sessions.pop(session_id or "", None)
    if session:
        shutil.rmtree(session.folder, ignore_errors=True)
