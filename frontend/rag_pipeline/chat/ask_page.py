"""
Ask page of the Streamlit UI (app.py routes to it at /ask): ask questions of a
finished pipeline without going through the setup steps again.

Pipelines:
    this session's flow   once its 7 stages are done (even if the index wasn't saved)
    saved indexes         from vector_store/; those finished with all 7 stages keep
                          their settings (✅), others use the recommended settings

Layout: a conversation (oldest first) with the question box pinned at the bottom,
like a chat app. Enter sends, Shift+Enter adds a line. Above the box:
    Ask query with LLM   retrieval, then the selected model (or Auto model routing,
                         backend/model_router) writes an answer from the chunks
    Ask without LLM      retrieval only: the chunks
    LLM model / router and Top K

Uses GET /rag/ask (the pipelines and LLMs) and POST /rag/ask (a question) from backend/rag_pipeline/api/ask.py.
"""

import json
import re
import time

import requests
import streamlit as st

from rag_pipeline.chat.chat_client import ASK_URL, CHATS_URL, load_chat, new_chat
from rag_pipeline.chat.constants import (AUTO, AUTO_PIPELINE, CACHE_LABELS, NEW_CHAT, REWRITE_LABELS,
                                         SESSION, TIER_ICON, WITH_LLM, WITHOUT_LLM)
from rag_pipeline.chat.rendering import agent_rows, params_label, render_turn, turn_model
from rag_pipeline.chat.styles import CHAT_CSS
from rag_pipeline.utils.rendering import apply_styles, display
from utils.api_client import API_URL, error_detail
from utils.formatting import fmt_seconds
from utils.page_header import title_bar


apply_styles(CHAT_CSS)




# Your input time runs from when the page is ready for a question (first shown, or
# the previous answer shown) until you click Ask.
st.session_state.setdefault("ask_ready_at", time.time())


try:
    response = requests.get(ASK_URL, timeout=10)
except requests.RequestException:
    st.error(f"Cannot reach the API at {API_URL}. Start it with: make api")
    st.stop()
if not response.ok:
    st.error(error_detail(response))
    st.stop()
saved = response.json()["pipelines"]
llm_models = response.json().get("models", [])
router_model = response.json().get("router_model", "")
cache_info = response.json().get("cache") or {"modes": {"none": "No cache"}, "default_mode": "none",
                                               "threshold": 0.92, "entries": 0, "hits": 0}

# This browser's flow (from the RAG Pipeline Analyzer page), once all 7 stages are done.
flow = st.session_state.get("flow") or {}
session_done = bool(flow.get("results", {}).get("retrieval"))

choices, labels, details = [], {}, {}
if saved or session_done:
    choices.append(AUTO_PIPELINE)
    labels[AUTO_PIPELINE] = "🧭 Auto: the orchestrator picks"
    details[AUTO_PIPELINE] = ("The orchestrator agent reads each question and picks the pipeline "
                              "most likely to answer it; files go to the 📄 docs agent, web pages to "
                              "the 🌐 URLs agent.")
if session_done:
    choices.append(SESSION)
    docs = flow["results"]["source"]["documents"]
    labels[SESSION] = "🟢 This session's flow"
    details[SESSION] = (f"{', '.join(d['name'] for d in docs)[:100]} · settings from your "
                        "finished flow (the index need not be saved)")
for item in saved:
    choices.append(item["name"])
    labels[item["name"]] = ("✅ " if item["completed"] else "⚪ ") + item["name"]
    details[item["name"]] = (
        f"{', '.join(item['documents'])[:100]} · {item['chunks']} chunks · {item['embedding']} · "
        f"FAISS {item['index_type']} · "
        + (f"pipeline finished {item['saved_at']}" if item["completed"]
           else "no finished pipeline: recommended settings"))





with st.sidebar:
    # Sessions (projects) saved in MongoDB by chat_store.py; the newest first.
    st.header("💬 Sessions")
    try:
        chat_response = requests.get(CHATS_URL, timeout=10)
        chats = chat_response.json()["sessions"] if chat_response.ok else None
        chats_error = None if chat_response.ok else error_detail(chat_response)
    except requests.RequestException as exc:
        chats, chats_error = None, str(exc)
    if chats is None:
        st.warning(f"Chat history is off: {chats_error}")
    else:
        current = st.session_state.get("ask_chat_id")
        if st.button("➕ New session", width="stretch", disabled=current is None):
            new_chat()
            st.rerun()
        by_chat = {c["id"]: c for c in chats}
        options = ([] if current in by_chat else [NEW_CHAT]) + [c["id"] for c in chats]
        picked = st.radio(
            "Sessions", options, index=options.index(current if current in by_chat else NEW_CHAT),
            format_func=lambda c: "🆕 New session (saved on the first question)" if c == NEW_CHAT
            else f"{by_chat[c]['name']} · {by_chat[c]['turns']} question{'s' * (by_chat[c]['turns'] != 1)}",
            label_visibility="collapsed")
        if picked != NEW_CHAT and picked != current:  # open a previous session
            load_chat(picked)
            st.rerun()
        if current in by_chat:
            this = by_chat[current]
            name_col, save_col = st.columns([3, 1], vertical_alignment="bottom")
            new_name = name_col.text_input("Session name", value=this["name"], max_chars=80,
                                           key=f"chat_name_{current}")
            if save_col.button("✏️", help="Rename this session", width="stretch") and new_name.strip():
                renamed = requests.patch(f"{CHATS_URL}/{current}", json={"name": new_name}, timeout=10)
                if not renamed.ok:
                    st.error(error_detail(renamed))
                st.rerun()
            totals = this.get("totals") or {}
            st.caption(f"Started {this['created_at'][:16].replace('T', ' ')} · input "
                       f"{fmt_seconds(totals.get('input_seconds', 0))} · processing "
                       f"{fmt_seconds(totals.get('processing_seconds', 0) + totals.get('load_seconds', 0))}"
                       + (f" · ${totals['cost']:.4f}" if totals.get("cost") else ""))
            # Delete this session, after a confirmation (it can't be undone).
            if st.session_state.get("ask_confirm_delete") != current:
                if st.button("🗑️ Delete session", width="stretch",
                             help="Delete this session and all its questions from MongoDB"):
                    st.session_state.ask_confirm_delete = current
                    st.rerun()
            else:
                st.warning(f"Delete **{this['name']}** and its {this['turns']} question"
                           f"{'s' * (this['turns'] != 1)}? This can't be undone.")
                yes_col, no_col = st.columns(2)
                if yes_col.button("Yes, delete", type="primary", width="stretch"):
                    deleted = requests.delete(f"{CHATS_URL}/{current}", timeout=10)
                    st.session_state.pop("ask_confirm_delete", None)
                    if deleted.ok:
                        new_chat()
                    else:
                        st.session_state.ask_chat_warning = f"Not deleted: {error_detail(deleted)}"
                    st.rerun()
                if no_col.button("Cancel", width="stretch"):
                    st.session_state.pop("ask_confirm_delete", None)
                    st.rerun()
        # Delete the whole chat history (every session and question), after a confirmation.
        if chats:
            total_turns = sum(c["turns"] for c in chats)
            if not st.session_state.get("ask_confirm_delete_all"):
                if st.button("🗑️ Delete all history", key="ask_delete_all", width="stretch",
                             help="Delete every session and every question from MongoDB"):
                    st.session_state.ask_confirm_delete_all = True
                    st.rerun()
            else:
                st.error(f"Delete the **whole chat history**: all {len(chats)} session"
                         f"{'s' * (len(chats) != 1)} and {total_turns} question"
                         f"{'s' * (total_turns != 1)}, with their answers and timings? "
                         "This can't be undone.")
                yes_col, no_col = st.columns(2)
                if yes_col.button("Yes, delete all", type="primary", key="ask_delete_all_yes", width="stretch"):
                    deleted = requests.delete(CHATS_URL, params={"confirm": "true"}, timeout=30)
                    st.session_state.pop("ask_confirm_delete_all", None)
                    st.session_state.pop("ask_confirm_delete", None)
                    if deleted.ok:
                        new_chat()
                        gone = deleted.json()
                        st.session_state.ask_history_deleted = (gone["sessions_deleted"], gone["turns_deleted"])
                    else:
                        st.session_state.ask_chat_warning = f"Not deleted: {error_detail(deleted)}"
                    st.rerun()
                if no_col.button("Cancel", key="ask_delete_all_no", width="stretch"):
                    st.session_state.pop("ask_confirm_delete_all", None)
                    st.rerun()
    if gone := st.session_state.pop("ask_history_deleted", None):
        st.toast(f"🗑️ Deleted the chat history: {gone[0]} sessions, {gone[1]} questions")
    st.divider()
    st.header("Pipelines")
    if choices:
        choice = st.radio("Pipeline", choices, format_func=lambda c: labels[c],
                          label_visibility="collapsed", key="ask_pipeline")
        if choice in (AUTO_PIPELINE, SESSION):
            if choice == SESSION:
                st.caption(details[choice])
        elif st.session_state.get("ask_confirm_index") != choice:
            info_col, icon_col = st.columns([6, 1], vertical_alignment="center")
            info_col.caption(details[choice])
            # A small 🗑️ icon: asks for confirmation before anything is deleted.
            if icon_col.button("🗑️", key="ask_delete_index", help="Delete this saved index"):
                st.session_state.ask_confirm_index = choice
                st.rerun()
        else:
            st.warning(f"Delete the saved index **{choice}**? Its FAISS index, chunks and pipeline "
                       "settings are removed from disk. This can't be undone.")
            yes_col, no_col = st.columns(2)
            if yes_col.button("Yes, delete", type="primary", key="ask_delete_yes", width="stretch"):
                deleted = requests.delete(f"{API_URL}/rag/indexes/{choice}", timeout=30)
                st.session_state.pop("ask_confirm_index", None)
                if deleted.ok:
                    st.session_state.pop("ask_pipeline", None)  # back to 🧭 Auto
                    st.session_state.ask_index_deleted = choice
                else:
                    st.session_state.ask_chat_warning = f"Not deleted: {error_detail(deleted)}"
                st.rerun()
            if no_col.button("Cancel", key="ask_delete_no", width="stretch"):
                st.session_state.pop("ask_confirm_index", None)
                st.rerun()
    else:
        choice = None
    if gone := st.session_state.pop("ask_index_deleted", None):
        st.toast(f"🗑️ Deleted the saved index {gone}")


main, right = st.columns([2, 1])
right = right.container(key="ask_right_panel")  # scrolls on its own (CSS above)

with main:
    title_bar("💬 Query/Prompt",
              "Ask questions of a finished pipeline: no document, chunking or other setup steps.",
              current="rag_pipeline/chat/ask_page.py")
    if not choice:
        st.info("No pipeline yet. On the RAG Pipeline Analyzer page, run all 7 stages (tick "
                "**Run all steps with the recommended values** for a quick start) with **Save the "
                "index to disk** on, and ask one question at Retrieval. It then appears here.")
        st.stop()


# ---- Bottom bar (pinned, like a chat app): mode, model, Top K, then the question box.
by_id = {m["id"]: m for m in llm_models}
model_ids = [AUTO] + [m["id"] for m in llm_models]


def model_label(model_id):
    if model_id == AUTO:
        return f"🤖 Auto model routing (router: {router_model})"
    m = by_id[model_id]
    return f"{m['name']} · {TIER_ICON[m['tier']]}" + ("" if m["available"] else " · ⛔ not usable")


cache_modes = [m for m in CACHE_LABELS if m in cache_info["modes"]]
# Defaults, so the panel's title can show the values before the widgets are drawn.
for key, value in {"ask_mode": WITH_LLM, "ask_model": AUTO, "ask_top_k": 3,
                   "ask_cache_mode": "semantic" if "semantic" in cache_modes else cache_modes[0],
                   "ask_cache_threshold": float(cache_info["threshold"]),
                   "ask_hybrid_threshold": float(cache_info.get("hybrid_threshold", 0.85)),
                   "ask_rewrite": "off"}.items():
    st.session_state.setdefault(key, value)
ss = st.session_state
summary = (("🤖 " + ("Auto routing" if ss.ask_model == AUTO else by_id.get(ss.ask_model, {}).get("name", ss.ask_model))
            if ss.ask_mode == WITH_LLM else "📄 Without LLM")
           + f" · Top K {ss.ask_top_k} · ⚡ {CACHE_LABELS[ss.ask_cache_mode].split(' (')[0]}"
           + (f" {ss.ask_cache_threshold:.2f}" if ss.ask_cache_mode == "semantic" else "")
           + (f" {ss.ask_hybrid_threshold:.2f}" if ss.ask_cache_mode == "hybrid" else "")
           + {"off": "", "fallback": " · 🧠 LLM query fallback", "always": " · 🧠 LLM query rewrite"}[ss.ask_rewrite])

with st.bottom:
    # Same 2:1 split as the page, so the box is as wide as the conversation column.
    bar, _ = st.columns([2, 1])
with bar:
    # Every setting in one panel, closed by default; its title shows the current values.
    # key: stays open or closed as you left it, even when its title changes.
    with st.expander(f"⚙️ Parameters: {summary}", expanded=False, key="ask_params_panel"):
        mode_col, model_col, k_col = st.columns([1.3, 2.2, 0.7], vertical_alignment="bottom")
        mode = mode_col.radio("Answer with", [WITH_LLM, WITHOUT_LLM], key="ask_mode",
                              help="With LLM: retrieval, then the model writes an answer from the "
                                   "chunks. Without LLM: retrieval only, the chunks.")
        model_id = model_col.selectbox(
            "LLM model / router", model_ids, format_func=model_label, key="ask_model",
            disabled=mode == WITHOUT_LLM,
            help="Auto model routing: a lite router model reads your question and picks the "
                 "cheapest model that can answer it well (lite for lookups, large for reasoning); "
                 "rules decide if the router fails.")
        top_k = k_col.number_input("Top K", min_value=1, max_value=50, step=1, key="ask_top_k",
                                   help="Chunks to retrieve; the pipeline's other settings are reused.")
        cache_col, threshold_col = st.columns([2, 1.5], vertical_alignment="bottom")
        cache_mode = cache_col.selectbox(
            "Answer cache", cache_modes, format_func=CACHE_LABELS.get, key="ask_cache_mode",
            help="Semantic: reuse an earlier answer to a question with the same meaning. Hybrid: "
                 "a lower meaning bar, but the keywords must match too (so 'skills in AI' never "
                 "reuses 'skills in python'). Fixed: only the same question again (case and "
                 "spaces ignored). Only within the same pipeline, LLM choice, model and Top K.")
        if cache_mode == "hybrid":
            cache_threshold = threshold_col.slider(
                "Hybrid match needed", 0.70, 1.0, step=0.01, key="ask_hybrid_threshold",
                help="Meaning similarity needed; the keywords must also be the same (question "
                     "words, pronouns and plurals ignored).")
        else:
            cache_threshold = threshold_col.slider(
                "Semantic match needed", 0.80, 1.0, step=0.01, key="ask_cache_threshold",
                disabled=cache_mode != "semantic",
                help="How alike two questions must be (cosine similarity) to reuse an answer. Lower "
                     "reuses more but may match questions that only sound alike, e.g. phone vs email.")
        query_rewrite = st.selectbox(
            "Understand query with LLM", list(REWRITE_LABELS), format_func=REWRITE_LABELS.get,
            key="ask_rewrite",
            help="A lite LLM rewrites your question into the document's words before searching: "
                 "expands abbreviations and slang (gcloud → Google Cloud Platform), fixes typos, "
                 "translates. Off = the normal search (free, instant). Only when search finds "
                 "nothing = the LLM is called just for those questions. Always = every question "
                 "(about 1-2 s and a fraction of a cent each). Works with or without the answer LLM.")
        info_col, clear_col = st.columns([3, 1], vertical_alignment="center")
        info_col.caption(f"{cache_info['entries']} answers cached · reused {cache_info['hits']} "
                         f"times · kept {cache_info.get('ttl_hours', 24):g} h")
        if clear_col.button("🗑️ Clear cache", disabled=not cache_info["entries"], width="stretch"):
            requests.delete(f"{ASK_URL}/cache", timeout=10)
            st.rerun()
    prompt = st.chat_input("💬 Your question / Prompt  (Enter to send · Shift+Enter for a new line · "
                           "📎 attach a .pdf/.docx or paste a URL to add it)",
                           key="ask_prompt", height=110, max_chars=500, accept_file=True,
                           file_type=["pdf", "docx"])

















def ask(query, params, retry=False, upload=None):
    """Send the message (saved to the current session); returns (answer, timing) or None."""
    input_seconds = time.time() - st.session_state.ask_ready_at
    with_llm = params["answer_with"] == "llm"
    payload = {"query": query, "top_k": params["top_k"], "llm": with_llm,
               "cache": params["cache"], "cache_threshold": params["cache_threshold"],
               "query_rewrite": params["query_rewrite"], "model": params["model"],
               "chat_id": st.session_state.get("ask_chat_id"), "input_seconds": input_seconds,
               "pipeline_label": params["pipeline_label"], "model_label": params["model_label"],
               "retry": retry}
    if session_done:  # the orchestrator may also pick this browser's flow
        payload["session_id"] = flow["session_id"]
    payload["pipeline"] = params["pipeline"]
    busy = ("📥 Adding the document (every pipeline stage runs; 20-60 s)..." if upload
            or re.search(r"https?://", query) else
            "Searching and asking the LLM..." if with_llm else "Searching...")
    with st.spinner(busy):
        try:
            if upload:
                response = requests.post(f"{ASK_URL}/upload", data={"payload": json.dumps(payload)},
                                         files={"file": (upload.name, upload.getvalue())}, timeout=600)
            else:
                response = requests.post(ASK_URL, json=payload, timeout=600)
        except requests.RequestException as exc:
            st.error(f"Ask failed: {exc}")
            return None
    if not response.ok:
        st.error(error_detail(response))
        return None
    answer = response.json()
    chat = answer.get("chat") or {}
    if chat.get("saved"):
        st.session_state.ask_chat_id = chat["session"]["id"]
    elif chat.get("error"):
        st.session_state.ask_chat_warning = f"Not saved to the chat history: {chat['error']}"
    st.session_state.ask_answer = answer
    st.session_state.ask_ready_at = time.time()  # the next question's input starts now
    return answer, {"input_seconds": input_seconds,
                    "processing_seconds": answer["processing_seconds"],
                    "load_seconds": answer.get("load_seconds", 0.0),
                    "steps": answer.get("step_timings", []), "load_steps": answer.get("load_steps", [])}






with main:
    # ---- Conversation: oldest first, the newest just above the question box.
    chat = st.session_state.setdefault("ask_chat", [])
    if warning := st.session_state.pop("ask_chat_warning", None):
        st.warning(warning)
    if not chat and not prompt:
        st.caption("Type a question below and press Enter. Paste a URL or attach a file to add a document.")
    for i, turn in enumerate(chat):
        render_turn(turn, f"{st.session_state.get('ask_chat_id', 'new')}_turn{i}", latest=i == len(chat) - 1)
    # A rewritten question clicked on a fallback card is asked like a typed one.
    # A typed message (maybe with a file), or one queued by a button: a retry the user
    # allowed, a rewritten question or a starter question (with their own overrides).
    pending = st.session_state.pop("ask_pending", None)
    text = (prompt.text if prompt is not None and hasattr(prompt, "text") else prompt) or ""
    files = list(getattr(prompt, "files", None) or [])
    if pending:
        text, files = pending["query"], []
    if text.strip() or files:
        query = text.strip() or f"add {files[0].name}"
        params = {"pipeline": SESSION if choice == SESSION else choice, "pipeline_label": labels[choice],
                  "answer_with": "llm" if mode == WITH_LLM else "without_llm",
                  "model": model_id if mode == WITH_LLM else None,
                  "model_label": model_label(model_id) if mode == WITH_LLM else None,
                  "top_k": int(top_k), "cache": cache_mode, "cache_threshold": float(cache_threshold),
                  "query_rewrite": query_rewrite}
        overrides = (pending or {}).get("overrides") or {}
        params.update(overrides)
        if "pipeline" in overrides:
            params["pipeline_label"] = labels.get(overrides["pipeline"], overrides["pipeline"])
        if "model" in overrides and params["answer_with"] == "llm":
            params["model_label"] = model_label(overrides["model"]) if overrides["model"] in by_id or \
                overrides["model"] == AUTO else overrides["model"]
        if (pending or {}).get("retry"):
            params["retry"] = True
        if files:
            params["attachment"] = files[0].name
        with st.chat_message("user"):
            st.markdown(("🔁 " if params.get("retry") else "") + query
                        + (f"  \n📎 {files[0].name}" if files else ""))
            st.caption(("Retry by the 🛟 fallback agent, allowed by you · " if params.get("retry") else "")
                       + params_label(params))
        with st.chat_message("assistant", avatar="🤖" if mode == WITH_LLM else "📄"):
            with st.spinner("🧭 The orchestrator is routing your message..."):
                reply = ask(query, params, retry=bool(params.get("retry")), upload=files[0] if files else None)
        if reply:
            answer, timing = reply
            chat.append({"query": query, "params": params, "answer": answer, "timing": timing})
            st.rerun()  # redraw from the saved turn, and show the session on the left

with right:
    answer = st.session_state.get("ask_answer")
    route = ((answer or {}).get("agent") or {}).get("route") or {}
    if rows := agent_rows(answer or {}):
        st.subheader("🧭 Time per agent")
        st.table(rows)

    if answer and answer.get("pipeline") and answer.get("settings"):
        pipeline, settings = answer["pipeline"], answer["settings"]
        st.subheader("Pipeline used")
        st.caption(f"{pipeline['name'][:80]} · {pipeline['chunks']} chunks · settings: "
                   f"{pipeline['settings_from']} · {answer['processing_seconds'] * 1000:.0f} ms")
        retrieval = settings["retrieval"]
        rows = [
            ("Chunking", f"{settings['chunking'].get('method', '?')} {settings['chunking'].get('size', '')}"),
            ("Embedding", settings["embedding"].get("embedding", "?")),
            ("Vector store", f"FAISS {settings['vector_store'].get('index_type', '?')}"),
            ("Guardrails", settings["guardrails"]["engine"] if settings["guardrails"]["enabled"] else "off"),
            ("Search", retrieval.get("search_mode")),
            ("Requery", retrieval.get("requery")),
            ("Reranker", retrieval.get("reranker")),
            ("Min score", retrieval.get("min_score")),
        ]
        if (llm := answer.get("llm")) and llm.get("name"):
            rows.append(("LLM", f"{llm['name']} ({llm['tier']}, "
                                f"{'auto' if llm['mode'] == 'auto' else 'selected'})"))
        st.markdown("  \n".join(f"<small>**{k}:** {display(v)}</small>" for k, v in rows),
                    unsafe_allow_html=True)
    # Time per step stays with each answer in the conversation (its ⏱️ expander).
    chat = st.session_state.get("ask_chat") or []
    if chat:
        st.subheader("⏱️ Time per question")
        rows = []
        for turn in chat:  # every question of this session, oldest first
            timing = turn["timing"]
            if timing.get("load_seconds"):
                rows.append({"Question": "⏳ pipeline load (once)", "Model": "—", "Your input": "—",
                             "Processing": fmt_seconds(timing["load_seconds"])})
            rows.append({"Question": turn["query"][:40], "Model": turn_model(turn),
                         "Your input": fmt_seconds(timing["input_seconds"]),
                         "Processing": fmt_seconds(timing["processing_seconds"])})
        rows.append({"Question": "**Total**", "Model": "",
                     "Your input": fmt_seconds(sum(t["timing"]["input_seconds"] for t in chat)),
                     "Processing": fmt_seconds(sum(t["timing"]["processing_seconds"]
                                                   + t["timing"].get("load_seconds", 0) for t in chat))})
        st.table(rows)

