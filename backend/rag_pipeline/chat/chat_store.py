"""
MongoDB store for the Ask page's conversations: every question with its answer,
the parameters it used and its timings, grouped into sessions (projects).

Database CHAT_DB (default rag_pipeline_analyzer), using MONGO_URI from .env:

    chat_sessions   one document per session (project)
        _id          session id (uuid)
        number       1, 2, 3, ... (the default name is "Session <number>")
        name         editable at any time
        created_at, updated_at
        turns        questions asked
        totals       {input_seconds, processing_seconds, load_seconds, cost}
        pipelines    pipelines used
        last_question

    chat_turns      one document per question
        _id, session_id, turn (1, 2, ...), created_at
        query
        params       {pipeline, pipeline_label, answer_with, model, model_label, top_k,
                      cache, cache_threshold, query_rewrite}
        timing       {input_seconds, processing_seconds, load_seconds,
                      steps: [{name, title, detail, seconds}], load_steps: [...]}
        llm          {model, name, tier, mode, tokens, cost} or None
        cache_hit    true when the answer came from the answer cache
        answer       the full POST /rag/ask response (results, LLM answer, guardrails, ...)
"""

import os
import threading
import uuid
from datetime import datetime, timezone


from utils.mongo import MongoNotConfigured, get_database
CHAT_DB = os.getenv("CHAT_DB", "rag_pipeline_analyzer")

_indexed = False
_lock = threading.Lock()
ChatStoreError = MongoNotConfigured  # MongoDB is not configured; the message says why


def _db():
    """The chat database (MongoDB client shared with the products: utils/mongo.py)."""
    global _indexed
    db = get_database(CHAT_DB)
    with _lock:
        if not _indexed:
            from pymongo import ASCENDING, DESCENDING
            db.chat_sessions.create_index([("updated_at", DESCENDING)])
            db.chat_turns.create_index([("session_id", ASCENDING), ("turn", ASCENDING)])
            _indexed = True
    return db


def _now():
    return datetime.now(timezone.utc)


def _public(doc):
    """JSON-friendly copy: _id -> id, datetimes -> ISO strings."""
    if doc is None:
        return None
    out = {("id" if k == "_id" else k): v for k, v in doc.items()}
    for key in ("created_at", "updated_at"):
        if isinstance(out.get(key), datetime):  # MongoDB returns UTC without a zone: show local time
            when = out[key] if out[key].tzinfo else out[key].replace(tzinfo=timezone.utc)
            out[key] = when.astimezone().isoformat(timespec="seconds")
    return out


def create_session(name=None):
    """A new session named "Session <n>" unless `name` is given."""
    db = _db()
    last = db.chat_sessions.find_one(sort=[("number", -1)], projection={"number": 1})
    number = (last or {}).get("number", 0) + 1
    doc = {"_id": uuid.uuid4().hex, "number": number,
           "name": (name or "").strip() or f"Session {number}",
           "created_at": _now(), "updated_at": _now(), "turns": 0, "pipelines": [],
           "last_question": "", "totals": {"input_seconds": 0.0, "processing_seconds": 0.0,
                                           "load_seconds": 0.0, "cost": 0.0}}
    db.chat_sessions.insert_one(doc)
    return _public(doc)


def list_sessions(limit=100):
    return [_public(d) for d in _db().chat_sessions.find().sort("updated_at", -1).limit(limit)]


def rename_session(session_id, name):
    name = (name or "").strip()
    if not name:
        raise ValueError("The name can't be empty.")
    result = _db().chat_sessions.find_one_and_update(
        {"_id": session_id}, {"$set": {"name": name[:80], "updated_at": _now()}},
        return_document=True)
    if not result:
        raise KeyError(f"No chat session {session_id!r}.")
    return _public(result)


def get_session(session_id):
    """The session and all its turns, oldest first."""
    db = _db()
    session = db.chat_sessions.find_one({"_id": session_id})
    if not session:
        raise KeyError(f"No chat session {session_id!r}.")
    turns = [_public(t) for t in db.chat_turns.find({"session_id": session_id}).sort("turn", 1)]
    return {"session": _public(session), "turns": turns}


def save_turn(session_id, query, params, answer, input_seconds):
    """Store one question; creates the session if `session_id` is empty. Returns the session."""
    db = _db()
    if not session_id or not db.chat_sessions.find_one({"_id": session_id}, {"_id": 1}):
        session_id = create_session()["id"]
    llm = answer.get("llm") or None
    llm_info = None
    if llm and llm.get("name"):
        llm_info = {"model": llm.get("model"), "name": llm.get("name"), "tier": llm.get("tier"),
                    "mode": llm.get("mode"), "routed_by": llm.get("routed_by"),
                    "tokens": llm.get("usage"), "cost": llm.get("cost")}
    cache_hit = bool((answer.get("cache") or {}).get("hit"))
    timing = {"input_seconds": round(float(input_seconds or 0), 3),
              "processing_seconds": answer.get("processing_seconds", 0.0),
              "load_seconds": answer.get("load_seconds", 0.0),
              "steps": answer.get("step_timings", []), "load_steps": answer.get("load_steps", [])}
    session = db.chat_sessions.find_one_and_update(
        {"_id": session_id},
        {"$inc": {"turns": 1, "totals.input_seconds": timing["input_seconds"],
                  "totals.processing_seconds": timing["processing_seconds"],
                  "totals.load_seconds": timing["load_seconds"],
                  "totals.cost": (0.0 if cache_hit else float((llm_info or {}).get("cost") or 0))
                                 + float((answer.get("agent") or {}).get("cost") or 0)},
         "$set": {"updated_at": _now(), "last_question": query[:200]},
         "$addToSet": {"pipelines": params.get("pipeline_label") or params.get("pipeline") or ""}},
        return_document=True)
    db.chat_turns.insert_one({
        "_id": uuid.uuid4().hex, "session_id": session_id, "turn": session["turns"],
        "created_at": _now(), "query": query, "params": params, "timing": timing,
        "llm": llm_info, "cache_hit": cache_hit, "answer": answer,
    })
    return _public(session)


def delete_session(session_id):
    """Permanently delete a session and all its questions; returns how many questions went."""
    db = _db()
    if not db.chat_sessions.find_one({"_id": session_id}, {"_id": 1}):
        raise KeyError(f"No chat session {session_id!r}.")
    turns = db.chat_turns.delete_many({"session_id": session_id}).deleted_count
    db.chat_sessions.delete_one({"_id": session_id})
    return {"deleted": session_id, "turns_deleted": turns}


def delete_all():
    """Permanently delete every session and every question: the whole chat history."""
    db = _db()
    turns = db.chat_turns.delete_many({}).deleted_count
    sessions = db.chat_sessions.delete_many({}).deleted_count
    return {"sessions_deleted": sessions, "turns_deleted": turns}
