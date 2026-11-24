"""Draws the conversation: questions, answers, agents, fallback cards and timings."""

import html
import json
import re

import streamlit as st

from rag_pipeline.chat.constants import CACHE_LABELS, SESSION, TIER_ICON, WITHOUT_LLM
from rag_pipeline.utils.rendering import chunk_card
from utils.formatting import fmt_seconds

def params_label(params):
    """One line with every parameter a question used (shown under it, also for saved ones)."""
    with_llm = params.get("answer_with") == "llm"
    cache = params.get("cache") or "none"
    parts = [params.get("pipeline_label") or params.get("pipeline") or "",
             (params.get("model_label") or params.get("model") or "LLM") if with_llm else WITHOUT_LLM,
             f"Top K {params.get('top_k')}",
             "⚡ " + CACHE_LABELS.get(cache, cache).split(" (")[0]
             + (f" {params['cache_threshold']:.2f}" if cache in ("semantic", "hybrid")
                and params.get("cache_threshold") else ""),
             "🧠 query " + {"off": "normal search", "fallback": "LLM fallback",
                            "always": "LLM rewrite"}.get(params.get("query_rewrite") or "off", "")]
    return " · ".join(p for p in parts if p)


def step_rows(turn):
    """Time per step for one question, in the main page's format."""
    timing = turn["timing"]
    rows = [{"Step": f"✅ Your question: {turn['query'][:30]}",
             "Your input": fmt_seconds(timing["input_seconds"]), "Processing": "—"}]
    for step in timing.get("load_steps", []):  # only when this question loaded the pipeline
        rows.append({"Step": f"⏳ {step['title']}" + (f" · {step['detail']}" if step["detail"] else ""),
                     "Your input": "—", "Processing": fmt_seconds(step["seconds"])})
    for step in timing.get("steps", []):  # only the steps that ran
        rows.append({"Step": f"✅ {step['title']}" + (f" · {step['detail']}" if step["detail"] else ""),
                     "Your input": "—", "Processing": fmt_seconds(step["seconds"])})
    rows.append({"Step": "**Total**", "Your input": fmt_seconds(timing["input_seconds"]),
                 "Processing": fmt_seconds(timing["processing_seconds"] + timing.get("load_seconds", 0))})
    return rows


def turn_model(turn):
    llm = turn["answer"].get("llm") or {}
    return ((llm.get("name") or ("LLM not called" if llm else "without LLM"))
            + (" ⚡ cache" if (turn["answer"].get("cache") or {}).get("hit") else ""))


def render_agents(answer, key, latest=False):
    """Who handled the message (the orchestrator's routing), and the fallback agent's reply."""
    agent = answer.get("agent") or {}
    route = agent.get("route") or {}
    if route.get("intent") == "rag" and route.get("agent"):
        picked = {"user": "your pick", "orchestrator": "picked by the orchestrator",
                  "rules": "picked by rules"}.get(route.get("pipeline_chosen_by"), "")
        pipe = "🟢 this session's flow" if route["pipeline"] == SESSION else route["pipeline"]
        st.caption(f"🧭 Orchestrator → **{agent.get('agent_title') or route['agent']}** · {pipe} ({picked})"
                   + (f" · {route['reason']}" if route.get("reason") else ""))
    if agent.get("reply"):  # smalltalk: the orchestrator answers itself
        st.markdown(agent["reply"])
        st.caption("🧭 Orchestrator replied directly (no search needed).")
    if ingest := agent.get("ingest"):
        render_ingest(ingest, agent.get("question"), key)
    fallback = agent.get("fallback")
    if not fallback:
        return
    decisions = st.session_state.setdefault("ask_retry_decisions", {})
    retry = fallback.get("retry")
    # The retry is offered on the latest answer only, and runs only if the user allows it.
    decision = decisions.get(key) or (None if retry and latest else "old")
    with st.container(border=True):
        st.caption("🛟 **Fallback agent**: the main agents couldn't answer this one, so I'm taking over.")
        st.markdown(f"**{fallback['message']}**")
        if fallback.get("reason"):
            st.caption(f"Why: {fallback['reason']}")
        if retry and decision is None:
            st.info(f"🔁 **I can try again on my own idea.** {retry['summary']}")
            yes, no = st.columns(2)
            if yes.button("✅ Yes, retry", key=f"{key}_retry_yes", type="primary", width="stretch"):
                decisions[key] = "yes"
                st.session_state.ask_pending = {"query": retry["query"], "overrides": retry["changes"],
                                                "retry": True}
                st.rerun()
            if no.button("No, show other options", key=f"{key}_retry_no", width="stretch"):
                decisions[key] = "no"
                st.rerun()
        else:
            if retry and decision == "yes":
                st.caption("🔁 You allowed the retry: its answer is below.")
            elif retry and decision == "no":
                st.caption("You chose not to retry. Here are other options:")
            if fallback.get("suggestions"):
                st.markdown("**Try one of these** (click to ask it):")
                for i, text in enumerate(fallback["suggestions"]):
                    if st.button(f"↻ {text}", key=f"{key}_sugg_{i}"):
                        st.session_state.ask_pending = {"query": text}
                        st.rerun()
            if fallback.get("options"):
                st.markdown("**Other options:**\n" + "\n".join(f"- {o}" for o in fallback["options"]))
        st.caption(f"Fallback agent · reply by {fallback.get('written_by', 'rules')}"
                   + (f" · ${fallback['cost']:.5f}" if fallback.get("cost") else ""))


def render_ingest(ingest, question, key):
    """The ingestion agent's report: what it built, each stage's time, starter questions."""
    with st.container(border=True):
        st.caption("📥 **Ingestion agent**" + (" · reused an existing pipeline" if ingest["reused"]
                                               else " · added a new pipeline"))
        st.markdown(f"**{ingest['message']}**")
        st.caption(f"Pipeline **{ingest['pipeline']}** · {'web page' if ingest['kind'] == 'urls' else 'document'}"
                   + (f" · {ingest['words']:,} words" if ingest.get("words") else "")
                   + f" · {ingest.get('chunks', '?')} chunks"
                   + ("".join(f" · {k.replace('_', ' ')}: {v}" for k, v in (ingest.get("settings") or {}).items())))
        if ingest.get("stages"):
            st.table([{"Stage": f"✅ {s['stage']}", "Time": fmt_seconds(s["seconds"]), "Result": s["summary"][:60]}
                      for s in ingest["stages"]]
                     + [{"Stage": "**Total**", "Time": fmt_seconds(sum(s["seconds"] for s in ingest["stages"])),
                         "Result": ""}])
        if question:
            st.caption(f"Your question, asked of the new pipeline: “{question}” ↓")
        elif ingest.get("questions"):
            st.markdown("**Ask it something** (click):")
            for i, text in enumerate(ingest["questions"]):
                if st.button(f"💬 {text}", key=f"{key}_ingest_q_{i}"):
                    st.session_state.ask_pending = {"query": text, "overrides": {"pipeline": ingest["pipeline"]}}
                    st.rerun()


def agent_rows(answer):
    """Time per agent: every agent that worked on the message, in order."""
    agent = answer.get("agent") or {}
    titles = {"orchestrator_agent": "🧭 Orchestrator", "docs_rag_agent": "📄 Docs RAG agent",
              "urls_rag_agent": "🌐 URLs RAG agent", "ingestion_agent": "📥 Ingestion agent",
              "fallback_agent": "🛟 Fallback agent"}
    rows = [{"Agent": titles.get(t["agent"], t["agent"]), "Did": f"{t['action']} · {t['detail'][:50]}",
             "Time": fmt_seconds(t["seconds"]), "Cost": f"${t['cost']:.5f}" if t.get("cost") else "—"}
            for t in agent.get("trace") or []]
    if rows:
        rows.append({"Agent": "**Total**", "Did": "",
                     "Time": fmt_seconds(sum(t["seconds"] for t in agent["trace"])),
                     "Cost": f"${sum(t.get('cost') or 0 for t in agent['trace']):.5f}"})
    return rows


def render_answer(answer, key="answer", latest=False):
    """One assistant turn: routing, the LLM answer (if asked), notes, then the retrieved chunks."""
    render_agents(answer, key, latest)
    fallback = (answer.get("agent") or {}).get("fallback")
    rq = answer.get("retriever_query") or {}
    cache = answer.get("cache") or {}
    rewrite = answer.get("query_rewrite")
    if rewrite:
        if rewrite.get("query"):
            when = "search found nothing, so " if rewrite["trigger"] != "always" else ""
            st.caption(f"🧠 {when.capitalize()}searched as “{rewrite['query']}”"
                       + ("" if rewrite.get("helped", True) else " · still nothing found"))
        else:
            st.caption("🧠 Query rewrite failed; searched as typed.")
    if cache.get("hit"):
        match = ("same question" if cache["method"] == "exact"
                 else f"{cache['similarity']:.2f} similar to “{cache['matched_question']}”")
        cost = f" and ${cache['saved_cost']:.5f}" if cache.get("saved_cost") else ""
        why = f" · {cache['why']}" if cache.get("why") and cache["method"] == "hybrid" else ""
        st.caption(f"⚡ From the cache ({match}) · saved {cache['saved_seconds']:.1f} s{cost}")
    report = answer.get("guardrails") or {}
    llm = answer.get("llm")
    if llm and not (fallback and not llm.get("text")):  # the fallback card replaces "not called"
        if llm.get("text"):
            st.markdown(llm["text"])
            route = ("🤖 Auto routing" + (f" by {llm['router_model']}" if llm["routed_by"] == "llm"
                                           else " by 🧭 orchestrator" if llm["routed_by"] == "orchestrator"
                                           else " by rules") if llm["mode"] == "auto" else "Selected by you")
            usage = llm["usage"]
            cost = f" · ${llm['cost']:.5f}" if llm.get("cost") is not None else ""
            why = f": {llm['reason']}" if llm["mode"] == "auto" else ""
            st.caption(f"**{llm['name']}** ({TIER_ICON.get(llm['tier'], '')}) · {route}{why} · "
                       f"{usage['prompt_tokens']} prompt + {usage['completion_tokens']} answer tokens{cost}")
            kinds = {"PERSON": "names", "EMAIL_ADDRESS": "emails", "PHONE_NUMBER": "phone numbers"}
            notes = []
            if llm.get("protected"):
                notes.append("🔒 Masked before the LLM: "
                             + ", ".join(kinds.get(k, k.lower().replace("_", " ")) for k in llm["protected"]))
            if llm.get("partial"):
                notes.append("🧩 Partial match: the documents may cover only part of this")
            if notes:
                st.caption(" · ".join(notes))
            if llm.get("fallback_from"):
                st.caption(f"⚠️ {llm['fallback_from']} failed, so {llm['model']} answered: "
                           + " | ".join(llm["errors"])[:300])
        elif llm.get("error"):
            st.error(llm["message"])
        else:
            st.caption(llm["message"])
    if fallback:  # the fallback card already explains it; keep the technical line small
        if answer.get("message") and answer["message"] != fallback["message"]:
            st.caption(answer["message"])
    elif report.get("blocked"):
        st.error(answer["message"] + " Nothing was searched or sent to the LLM; rephrase the "
                 "question without the blocked content.")
    elif answer.get("message") and not (llm and llm.get("partial")) and \
            answer["message"] != ((answer.get("agent") or {}).get("ingest") or {}).get("message") and \
            answer["message"] != (answer.get("agent") or {}).get("reply"):
        st.warning(answer["message"])
    if not answer.get("results"):
        return
    title = f"📄 Retrieved chunks ({len(answer['results'])})"
    if rq.get("changed"):
        title += f" · searched as “{' | '.join(rq.get('sent_to_retriever') or [])}”"
    # Without an LLM the chunks are the answer, so they start open.
    with st.expander(title, expanded=not llm):
        if rq.get("changed"):
            st.caption(rq.get("note", ""))
        if answer["message"] and llm and llm.get("partial"):
            st.caption(answer["message"])
        elif report.get("enabled") and not report.get("blocked"):
            st.caption(f"Guardrails ({report['engine']}): passed · confidence {report['confidence']}")
        for item in answer["results"]:
            chunk_card(item, flags=False)


def copy_icon(text, key):
    """A small 📋 icon that copies `text` to the clipboard (with a ✅ for a moment)."""
    safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", key)
    st.html(f"""
<button id="copy_{safe_key}" class="rag-copy" title="Copy question"
        data-text="{html.escape(json.dumps(text), quote=True)}">📋</button>
<script>
(() => {{
  const button = document.getElementById("copy_{safe_key}");
  if (!button || button.dataset.ready) return;
  button.dataset.ready = "1";
  button.addEventListener("click", async () => {{
    const text = JSON.parse(button.dataset.text);
    try {{ await navigator.clipboard.writeText(text); }}
    catch (e) {{  // older browsers or no permission: copy through a hidden text box
      const box = document.createElement("textarea");
      box.value = text; document.body.appendChild(box); box.select();
      document.execCommand("copy"); box.remove();
    }}
    button.textContent = "✅"; button.title = "Copied";
    setTimeout(() => {{ button.textContent = "📋"; button.title = "Copy question"; }}, 1500);
  }});
}})();
</script>""", unsafe_allow_javascript=True)


def render_turn(turn, key="turn", latest=False):
    retry = turn["params"].get("retry")
    with st.chat_message("user"):
        st.markdown(("🔁 " if retry else "") + turn["query"]
                    + (f"  \n📎 {turn['params']['attachment']}" if turn["params"].get("attachment") else ""))
        when = f"{turn['created_at'][11:16]} · " if turn.get("created_at") else ""
        st.caption(when + ("Retry by the 🛟 fallback agent, allowed by you · " if retry else "")
                   + params_label(turn["params"]))
        copy_icon(turn["query"], key)
    with st.chat_message("assistant", avatar="🤖" if turn["answer"].get("llm") else "📄"):
        render_answer(turn["answer"], key, latest)
        if rows := agent_rows(turn["answer"]):
            with st.expander(f"🧭 Time per agent · {rows[-1]['Time']}"):
                st.table(rows)
        with st.expander(f"⏱️ Time per step · {fmt_seconds(turn['timing']['processing_seconds'] + turn['timing'].get('load_seconds', 0))}"):
            st.table(step_rows(turn))
