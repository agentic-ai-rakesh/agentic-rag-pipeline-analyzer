"""Stage 7, Retrieval: what was searched, the guardrail report, the chunks and suggestions."""

import streamlit as st

from rag_pipeline.utils.rendering import CHECK_ICONS, chunk_card


def suggest_search(params):
    """Button callback: run the retrieval stage again with these params."""
    st.session_state.pending_submit = params


def show_retriever_query(result):
    """What the retriever searched, only when it isn't the question as typed."""
    rq = result.get("retriever_query")
    if not rq or not rq["sent_to_retriever"]:
        return
    if rq.get("changed") or rq["after_guardrails"] != rq["question"]:
        st.caption("🔎 Searched as: " + " | ".join(f"“{q}”" for q in rq["sent_to_retriever"])
                   + (f" · {rq['note']}" if rq.get("note") else ""))


def show_suggestions(result):
    tips = result.get("suggestions") or {}
    if not any(tips.get(key) for key in ("queries", "settings", "notes")):
        return
    st.markdown("**Suggestions**")
    for note in tips.get("notes", []):
        st.caption(f"💡 {note}")
    # The form's current values; a suggestion changes only its own fields.
    current = {f["name"]: f["default"] for f in st.session_state.flow["ask"]["fields"] if f["type"] != "file"}
    current["query"] = result["query"]
    for i, tip in enumerate(tips.get("queries", [])):
        st.button(f"🔁 {tip['query']}", key=f"tip_query_{i}", help=tip["why"],
                  on_click=suggest_search, args=({**current, "query": tip["query"]},))
    for i, tip in enumerate(tips.get("settings", [])):
        st.button(f"⚙️ {tip['label']}", key=f"tip_setting_{i}", help=tip["why"],
                  on_click=suggest_search, args=({**current, **tip["params"]},))


def show_retrieval(result):
    show_retriever_query(result)
    report = result["guardrails"]
    if report["blocked"]:
        st.error(result["message"])
    elif result["message"]:
        st.warning(result["message"])
    if report["checks"]:
        label = "blocked" if report["blocked"] else f"confidence {report['confidence'] or 'n/a'}"
        with st.expander(f"Guardrail report ({report['engine']}): {label}", expanded=report["blocked"]):
            st.table([{"Stage": c["stage"], "Check": c["check"], "Engine": c["engine"],
                       "Status": CHECK_ICONS.get(c["status"], c["status"]), "Detail": c["detail"]}
                      for c in report["checks"]])
    for item in result["results"]:
        chunk_card(item)
    show_suggestions(result)
