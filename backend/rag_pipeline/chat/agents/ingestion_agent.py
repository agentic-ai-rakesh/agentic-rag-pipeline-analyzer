"""
Ingestion agent: adds a new document to the knowledge base from the chat, without
the step-by-step RAG Pipeline Analyzer page.

Task (DESCRIPTION below). The orchestrator sends a message here when it
holds a URL to add ("add https://...", "index this page https://...", or just a URL),
or a .pdf/.docx file attached in the chat. The agent:
    1. checks whether the URL is already indexed (it reuses that pipeline unless the
       message asks to re-index or refresh it);
    2. runs the RAG flow headlessly with "Run all steps with the recommended values":
       document → chunking → embeddings → FAISS vector store (saved to disk) → evals
       → guardrails, each with the advisor's recommended settings;
    3. saves the pipeline settings (<index>.pipeline.json), so it appears as ✅ on the
       page and every agent can use it;
    4. reports what it built and each stage's time, plus 3 starter questions (written
       by a lite model from the topic words only, or by rules without an LLM).
If the message also asks a question ("what does https://... say about pricing?"), the
graph then sends that question to the matching RAG agent on the new pipeline.
"""

import os
import re
import time
from pathlib import Path

import model_router
from rag_pipeline import analyzer
from rag_pipeline.chat import saved_pipelines
from rag_pipeline.chat.agents import pipelines
from model_router import chat_model, parse_json
from utils.redact import redact_secrets
from rag_pipeline.chat.prompts.ingestion_prompt import INGESTION_PROMPT

NAME = "ingestion_agent"
TITLE = "📥 Ingestion agent"
DESCRIPTION = ("Add a new document to the knowledge base from the chat: download the URL or read the "
               "attached .pdf/.docx, run every pipeline stage with the recommended settings (chunking, "
               "embeddings, FAISS vector store, evals, guardrails), save it as a new pipeline, and report "
               "what was built, how long each stage took, and good first questions.")
INGESTION_MODEL = os.getenv("INGESTION_MODEL", model_router.ROUTER_MODEL)
URL = re.compile(r"https?://[^\s<>\"')\]]+", re.I)
# Words that ask to add or refresh a document rather than ask about it.
COMMAND = re.compile(r"\b(add|index|ingest|load|learn|read|import|save|upload|process|"
                     r"please|this|the|that|page|url|link|site|website|document|doc|file|pdf|"
                     r"and|to|it|into|knowledge|base|kb|my|re-?index|refresh|update|again|from)\b", re.I)
REFRESH = re.compile(r"\b(re-?index|refresh|update|again|re-?load)\b", re.I)


def find_url(text):
    match = URL.search(text or "")
    return match.group(0).rstrip(".,;") if match else None


def follow_up_question(text):
    """The question left in a message once the URL and the add/index words are removed."""
    rest = URL.sub(" ", text or "")
    words = re.findall(r"[\w'-]+", COMMAND.sub(" ", rest))
    if ("?" in rest and len(words) >= 2) or len(words) >= 4:
        # "what does https://x say about y?" -> "what does this page say about y?"
        question = " ".join(URL.sub("this page", text).split()).strip(" :-")
        return re.sub(r"^(?:please\s+)?(?:add|index|ingest|load|read|import)\s+this page\s*(?:and\s+)?",
                      "", question, flags=re.I).strip() or None
    return None


def _existing_pipeline(url):
    for p in saved_pipelines.list_pipelines():
        if url in p["documents"] and p["completed"]:
            return p
    return None


def _build(source):
    """Run the whole flow with the recommended values; returns the session."""
    session = analyzer.new_session()
    if source.get("url"):
        params, upload = {"source_type": "url", "url": source["url"], "auto_run": True}, None
    else:
        params, upload = {"source_type": "upload", "auto_run": True}, (source["filename"], source["content"])
    state = analyzer.submit(session, "source", params, upload=upload)
    if analyzer.STEP_NAMES[session.current] != "retrieval":  # auto-run stopped at a stage
        raise analyzer.FlowError(state.get("message") or "The pipeline stopped before Retrieval.")
    if not analyzer.index_name(session):
        raise analyzer.FlowError("The index was built but not saved to disk.")
    # Retrieval settings too, so the pipeline counts as finished (✅) without a question.
    retrieval = analyzer.stage_values(session, "retrieval", {"query": "-"})
    retrieval.pop("query", None)
    session.params["retrieval"] = retrieval
    analyzer.save_pipeline(session)
    return session


def run(state):
    """LangGraph node: build (or reuse) the pipeline, then report."""
    started = time.perf_counter()
    request = state["request"]
    upload = request.get("upload")  # {"filename", "path"}: the bytes stay out of the traced state
    source = upload and {"filename": upload["filename"], "content": Path(upload["path"]).read_bytes()}
    url = None if source else find_url(request["query"])
    if not source and not url:
        return {"error": {"kind": "ingest_error", "agent": NAME, "message": "No URL or file to add."},
                "trace": [{"agent": NAME, "action": "nothing to add", "detail": "", "seconds": 0.0, "cost": None}]}
    existing = _existing_pipeline(url) if url and not REFRESH.search(request["query"]) else None
    report = {"reused": bool(existing)}
    try:
        if existing:
            name, kind, docs = existing["name"], existing["kind"], existing["documents"]
            report.update(chunks=existing["chunks"], stages=[])
        else:
            source = source or {"url": url}
            session = _build(source)
            name = analyzer.index_name(session)
            docs = [d["name"] for d in session.data["documents"]]
            kind = saved_pipelines.pipeline_kind(docs)
            settings = session.params
            report.update(
                chunks=len(session.data["chunks"]),
                words=sum(len(d["text"].split()) for d in session.data["documents"]),
                stages=[{"stage": analyzer.STEP_TITLES[s], "seconds": session.timings[s]["processing_seconds"],
                         "summary": session.summaries.get(s, "")}
                        for s in analyzer.STEP_NAMES if s in session.timings],
                settings={"chunking": f"{settings['chunking'].get('method')} {settings['chunking'].get('size', '')}",
                          "embedding": settings["embedding"].get("embedding"),
                          "vector_store": f"FAISS {settings['vector_store'].get('index_type')}",
                          "guardrails": settings["guardrails"].get("engine") if settings["guardrails"].get("enabled") else "off",
                          "search": settings["retrieval"].get("search_mode")})
    except (analyzer.FlowError, Exception) as exc:  # bad URL, unreadable file, model missing...
        return {"error": {"kind": "ingest_error", "agent": NAME, "message": redact_secrets(exc)[:400]},
                "trace": [{"agent": NAME, "action": "failed", "detail": redact_secrets(exc)[:120],
                           "seconds": round(time.perf_counter() - started, 4), "cost": None}]}
    report.update(pipeline=name, kind=kind, documents=docs)

    # Starter questions: a lite model from the topic words only (never the text), or rules.
    topics = pipelines.topic_words(name)[:20]
    message, questions, cost, by = None, [], None, "rules"
    usable = {m["id"] for m in model_router.list_models() if m["available"]}
    if request.get("llm") and INGESTION_MODEL in usable and not existing:
        try:
            reply = (INGESTION_PROMPT | chat_model(INGESTION_MODEL, max_tokens=250)).invoke({
                "name": Path(docs[0]).name if kind == "docs" else docs[0], "kind": kind,
                "words": report.get("words", "?"), "chunks": report["chunks"],
                "topic_words": ", ".join(topics) or "unknown"})
            data = parse_json(reply.content)
            message = str(data.get("message") or "")[:400] or None
            questions = [str(q)[:200] for q in data.get("questions", [])][:3]
            cost, by = reply.response_metadata.get("cost"), reply.response_metadata["name"]
        except Exception:
            pass
    if not message:
        what = "web page" if kind == "urls" else "document"
        message = (f"This {what} was already indexed as {name}, so I reused it." if existing else
                   f"Added the {what} as a new pipeline, {name}. You can ask about it now.")
    if not questions:
        questions = [f"What does it say about {w}?" for w in topics[:3]]
    report.update(message=message, questions=questions, written_by=by, cost=cost,
                  seconds=round(time.perf_counter() - started, 4))
    detail = (f"reused {name}" if existing else
              f"built {name} · {report['chunks']} chunks · {len(report['stages'])} stages")
    return {"ingest": report,
            "trace": [{"agent": NAME, "action": "reused" if existing else "indexed", "detail": detail,
                       "seconds": report["seconds"], "cost": cost}]}
