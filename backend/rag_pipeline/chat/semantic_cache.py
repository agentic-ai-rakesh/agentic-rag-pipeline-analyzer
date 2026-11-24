"""
Answer cache for the Ask page: reuse an earlier answer instead of searching and
calling the LLM again.

Modes:
    none       always run the question
    exact      reuse an answer for the same question (case and spaces ignored)
    semantic   also reuse one for a question with the same meaning: both are
               embedded with a sentence-transformers model and compared with
               cosine similarity; at or above SEMANTIC_CACHE_THRESHOLD (0.92)
               the earlier answer is reused. "what is genai" can match "what's
               GenAI?". Too low a threshold also matches questions that only
               sound alike ("his phone" vs "his email"), so keep it high.
    hybrid     meaning and keywords together, like hybrid search: a lower
               similarity bar (HYBRID_CACHE_THRESHOLD, 0.85) but the two
               questions must have the same keywords (question words, pronouns
               and plurals ignored), so "skills in AI" never reuses "skills in
               python" and "did he use before" never reuses "does he use", even
               though those score 0.95 on meaning alone.

An answer is reused only within the same scope: everything else that shaped it.
That is the pipeline (and its files, so a re-saved index starts afresh), with or
without LLM, the model ("auto" answers are reused for auto), and Top K.

Entries expire after CACHE_TTL_HOURS (24). They are kept in
ANSWER_CACHE_DIR/cache.json (default answer_cache/), so they survive restarts.
Not cached: questions the guardrails blocked, answers with no chunks, and LLM
errors.
"""

import json
import os
import threading
import time

import numpy as np

from utils.config import data_path

MODES = {"semantic": "Semantic cache (same meaning)",
         "hybrid": "Hybrid cache (meaning + keywords)",
         "exact": "Fixed cache (same question)", "none": "No cache"}
DEFAULT_MODE = os.getenv("ANSWER_CACHE_MODE", "semantic")
THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92"))
HYBRID_THRESHOLD = float(os.getenv("HYBRID_CACHE_THRESHOLD", "0.85"))
# Words that don't change what is asked; words like now, not, before, current do.
STOPWORDS = set("""a an the is are was were be been being am of to in on for and or what whats which
who whom whose how many much does do did doing have has had having he she his her hers him it its
they them their this that these those me my i you your we our us about tell please can could would
will shall should may might with by from at as there here give list show explain describe
""".split())
TTL_HOURS = float(os.getenv("CACHE_TTL_HOURS", "24"))
MODEL = os.getenv("SEMANTIC_CACHE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
MAX_ENTRIES = int(os.getenv("ANSWER_CACHE_MAX_ENTRIES", "1000"))
CACHE_DIR = data_path("ANSWER_CACHE_DIR", "answer_cache")  # rag/answer_cache/
CACHE_FILE = CACHE_DIR / "cache.json"

_lock = threading.Lock()
_entries = None  # loaded on first use: [{scope, question, normalized, vector, answer, saved_at, hits}]


def normalize(text):
    """Lower case, single spaces, no trailing punctuation: "What is RAG?" == "what is  rag"."""
    return " ".join(text.lower().split()).rstrip("?.! ")


def keywords(text):
    """Content words, lower case, crude singular/stem: "Which companies has he worked for?" -> {company, work}."""
    import re
    found = set()
    for word in re.findall(r"[a-z0-9+#]+", text.lower().replace("'s ", " ").replace("’s ", " ")):
        if word in STOPWORDS:
            continue
        if word.endswith("ed") and len(word) - 2 < 3:  # used -> use
            word = word[:-1]
        for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)] + repl
                break
        found.add(word)
    return found


def hybrid_match(similarity, query, cached_question, threshold=HYBRID_THRESHOLD):
    """(reused?, why) for the hybrid mode."""
    new, old = keywords(query), keywords(cached_question)
    if similarity < threshold:
        return False, f"meaning {similarity:.2f} < {threshold:.2f}"
    if new != old:
        diff = sorted(new ^ old)
        return False, f"meaning {similarity:.2f} but keywords differ: {', '.join(diff)}"
    return True, f"meaning {similarity:.2f} and the same keywords"


def _embed(text):
    from rag_pipeline.utils.embd import _load_sentence_transformer  # shared with the embedding stage
    vector = _load_sentence_transformer(MODEL).encode([text], normalize_embeddings=True)[0]
    return np.asarray(vector, dtype="float32")


def _load():
    global _entries
    if _entries is None:
        try:
            _entries = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.is_file() else []
        except ValueError:
            _entries = []
    now = time.time()
    _entries = [e for e in _entries if now - e["saved_at"] < TTL_HOURS * 3600]
    return _entries


def _save():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temp = CACHE_FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(_entries, ensure_ascii=False))
    temp.replace(CACHE_FILE)  # never leave a half-written file


def lookup(query, scope, mode=DEFAULT_MODE, threshold=THRESHOLD):
    """
    Returns (entry or None, info). info = {mode, method (exact/semantic/None), similarity,
    matched_question, closest (best similarity even when below the threshold), seconds}.
    """
    started = time.time()
    info = {"mode": mode, "method": None, "similarity": None, "matched_question": None,
            "closest": None, "closest_question": None, "threshold": threshold, "why": None}
    if mode == "none":
        return None, {**info, "seconds": 0.0}
    key = normalize(query)
    with _lock:
        entries = [e for e in _load() if e["scope"] == scope]
        hit = next((e for e in entries if e["normalized"] == key), None)
        if hit:
            info.update(method="exact", similarity=1.0, matched_question=hit["question"])
        elif mode in ("semantic", "hybrid") and entries:
            vector = _embed(query)
            scores = np.array([e["vector"] for e in entries], dtype="float32") @ vector
            best = int(np.argmax(scores))
            info.update(closest=round(float(scores[best]), 4), closest_question=entries[best]["question"])
            if mode == "semantic":
                if scores[best] >= threshold:
                    hit = entries[best]
                    info["why"] = f"meaning {scores[best]:.2f} ≥ {threshold:.2f}"
            else:  # hybrid: the closest question that also passes the keyword check
                for i in np.argsort(-scores)[:5]:
                    ok, why = hybrid_match(float(scores[i]), query, entries[i]["question"], threshold)
                    if info["why"] is None:
                        info["why"] = why  # why the closest one was or wasn't reused
                    if ok:
                        hit, info["why"] = entries[i], why
                        break
            if hit:
                info.update(method=mode, similarity=round(float(scores[entries.index(hit)]), 4),
                            matched_question=hit["question"])
        if hit:
            hit["hits"] = hit.get("hits", 0) + 1
    info["seconds"] = round(time.time() - started, 4)
    return hit, info


def store(query, scope, answer):
    """Keep `answer` for `query` in `scope` (replacing an exact duplicate)."""
    key = normalize(query)
    entry = {"scope": scope, "question": query, "normalized": key,
             "vector": [round(float(x), 6) for x in _embed(query)],
             "answer": answer, "saved_at": time.time(), "hits": 0}
    with _lock:
        entries = _load()
        entries[:] = [e for e in entries if not (e["scope"] == scope and e["normalized"] == key)]
        entries.append(entry)
        del entries[:-MAX_ENTRIES]  # oldest out first
        _save()


def stats():
    with _lock:
        entries = _load()
        return {"entries": len(entries), "hits": sum(e.get("hits", 0) for e in entries),
                "modes": MODES, "default_mode": DEFAULT_MODE, "threshold": THRESHOLD,
                "hybrid_threshold": HYBRID_THRESHOLD,
                "ttl_hours": TTL_HOURS, "model": MODEL}


def clear():
    """Forget every cached answer; returns how many there were."""
    global _entries
    with _lock:
        count = len(_load())
        _entries = []
        _save()
    return count


def forget_pipeline(name):
    """Drop the cached answers of a saved pipeline (when its index is deleted)."""
    global _entries
    with _lock:
        entries = _load()
        kept = [e for e in entries if not e["scope"].startswith(f"saved={name}@")]
        removed = len(entries) - len(kept)
        if removed:
            _entries = kept
            _save()
    return removed
