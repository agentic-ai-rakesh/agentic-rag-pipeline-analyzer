"""
RAG page of the Streamlit UI (app.py routes to it at /): a step-by-step wizard.

The pipeline stops before every stage and asks for its settings:

    Document → Chunking → Embeddings → Vector store → Evals → Guardrails → Retrieval

Everything goes through one API endpoint, POST /rag/flow (backend/rag_pipeline/api/flow.py). Each
response carries the next stage's form as JSON ("ask"), and this page renders it
generically, so a React UI can do the same.

Layout:
    left sidebar   the stages with their status and summary; Edit / Start over
    main column    results of finished stages, then the current stage's form
    right column   link to the Product page, session info, question history

Set API_URL in .env if the API is not on http://localhost:8100.
"""

import streamlit as st

from rag_pipeline.analyzer.flow_client import call_flow
from rag_pipeline.analyzer.forms import render_fields, show_recommendation
from rag_pipeline.analyzer.stages import SHOW, show_params
from rag_pipeline.analyzer.stages.retrieval import show_retrieval
from rag_pipeline.utils.rendering import apply_styles, display
from utils.formatting import fmt_seconds
from utils.page_header import title_bar


STATUS_ICONS = {"done": "✅", "current": "▶️", "pending": "⏳"}
SPINNER = {
    "source": "Reading the document...",
    "chunking": "Splitting into chunks...",
    "embedding": "Embedding the chunks (a neural model can take a minute)...",
    "vector_store": "Building the FAISS index...",
    "evals": "Running the evals...",
    "guardrails": "Loading the guardrail engine...",
    "retrieval": "Checking guardrails and retrieving...",
}


apply_styles()


# ---------------------------------------------------------------- API calls




if "flow" not in st.session_state:
    call_flow("start")
    if "flow" not in st.session_state:
        st.error(st.session_state.flow_error + " Start it with: make api")
        st.stop()

flow = st.session_state.flow


# ---------------------------------------------------------------- form rendering
















# ---------------------------------------------------------------- result rendering





























# ---------------------------------------------------------------- layout

if st.session_state.pop("apply_best", False):
    with st.spinner("Applying the best settings: chunking, embeddings and the vector store..."):
        call_flow("apply_best")
    flow = st.session_state.flow

pending = st.session_state.pop("pending_submit", None)
if pending is not None:
    with st.spinner(SPINNER["retrieval"]):
        call_flow("submit", step="retrieval", params=pending)
    flow = st.session_state.flow

steps = flow["steps"]
current = flow["current_step"]
# "Run all steps with the recommended values": one stage per rerun (auto_step), so the page
# shows which stage is running and the right panel's times update after each one.
auto_running = st.session_state.get("auto_running", False) and current != "retrieval"
if not auto_running:
    st.session_state.pop("auto_running", None)

with st.sidebar:
    st.header("RAG pipeline")
    for number, step in enumerate(steps, 1):
        icon = STATUS_ICONS[step["status"]]
        st.markdown(f"{icon} **{number}. {step['title']}**" + (" · ⚡ auto" if step.get("auto") else ""))
        if step["summary"]:
            st.caption(step["summary"])
        if step["status"] == "done" and step["name"] != current:
            if st.button("Edit", key=f"edit_{step['name']}"):
                st.session_state.pop("auto_running", None)
                call_flow("goto", step=step["name"])
                st.rerun()
    st.markdown("---")
    if st.button("Start over"):
        st.session_state.pop("auto_running", None)
        call_flow("end")  # the API returns 204; the next line starts a new flow
        call_flow("start")
        st.rerun()

main, right = st.columns([2, 1])

with right:
    st.subheader("Session")
    done = sum(step["status"] == "done" for step in steps)
    st.progress(done / len(steps), text=f"{done} of {len(steps)} stages done")

    # Below the session panel: how long each step waited for you, and how long it ran.
    st.subheader("⏱️ Time per step")
    rows = []
    for step in steps:
        if step["status"] == "current" and auto_running:
            rows.append({"Step": f"⚙️ {step['title']}", "Your input": "⚡ auto",
                         "Processing": "running…"})
        elif step["status"] == "current":
            waiting = f"{fmt_seconds(flow['timing']['waiting_seconds'])} so far"
            if step.get("runs"):  # retrieval: questions already asked
                waiting += f" (last {fmt_seconds(step['input_seconds'])})"
            rows.append({"Step": f"▶️ {step['title']}", "Your input": waiting,
                         "Processing": fmt_seconds(step.get("processing_seconds"))})
        elif step.get("runs"):
            rows.append({"Step": f"✅ {step['title']}",
                         "Your input": "⚡ auto" if step.get("auto") else fmt_seconds(step["input_seconds"]),
                         "Processing": fmt_seconds(step["processing_seconds"])})
        else:
            rows.append({"Step": f"⏳ {step['title']}", "Your input": "—", "Processing": "—"})
    timing = flow["timing"]
    rows.append({"Step": "**Total**", "Your input": fmt_seconds(timing["total_input_seconds"]),
                 "Processing": fmt_seconds(timing["total_processing_seconds"])})
    st.table(rows)
    retrieval = next((s for s in steps if s["name"] == "retrieval" and s.get("runs")), None)
    if retrieval and retrieval["runs"] > 1:
        st.caption(f"Retrieval: {retrieval['runs']} questions, "
                   f"{fmt_seconds(retrieval['total_processing_seconds'])} processing in all; "
                   "the table shows the last one.")

    # The values chosen at each finished stage.
    chosen = [s for s in steps if s.get("params")]
    if chosen:
        with st.expander("⚙️ Your selections"):
            for step in chosen:
                values = {k: v for k, v in step["params"].items()
                          if k not in ("questions",) and v not in ("", None, [])}
                st.markdown(f"**{step['title']}**  \n" + "  \n".join(
                    f"<small>{k.replace('_', ' ')}: {display(v)}</small>" for k, v in values.items()),
                    unsafe_allow_html=True)

    if flow.get("history"):
        st.subheader("Questions asked")
        for item in flow["history"]:
            status = "⛔ blocked" if item["blocked"] else f"{item['results']} results · {item['confidence'] or 'n/a'}"
            st.markdown(f"- {item['query']}  \n  <small>{status}</small>", unsafe_allow_html=True)

with main:
    title_bar("📄 RAG Pipeline Analyzer",
              "Document → chunking → embeddings → vector store → evals → guardrails → retrieval",
              current="rag_pipeline/analyzer/rag_page.py")

    # Results of the finished stages before the current one; the latest is open.
    finished = [s["name"] for s in steps if s["status"] == "done" and s["name"] != "retrieval"]
    current_index = [s["name"] for s in steps].index(current)

    # Auto-run: which stage is running, at the top while the finished results stay folded.
    if auto_running:
        number = current_index + 1
        with st.container(border=True):
            st.subheader(f"⚙️ Running all steps with the recommended values ({number} of {len(steps)})")
            for i, step in enumerate(steps):
                if step["name"] == "retrieval":
                    break
                if i < current_index:
                    st.markdown(f"✅ {i + 1}. {step['title']} · {fmt_seconds(step.get('processing_seconds'))}")
                elif i == current_index:
                    st.markdown(f"⚙️ **{i + 1}. {step['title']}: processing…**")
                else:
                    st.markdown(f"⏳ {i + 1}. {step['title']}")
            st.button("⏹ Stop after this step", key="auto_stop",
                      on_click=lambda: st.session_state.pop("auto_running", None))
    finished = [name for name in finished if [s["name"] for s in steps].index(name) < current_index]
    for name in finished:
        title = next(s["title"] for s in steps if s["name"] == name)
        summary = next(s["summary"] for s in steps if s["name"] == name)
        with st.expander(f"✅ {title}: {summary}", expanded=name == flow.get("ran") and not auto_running):
            show_params(next(s["params"] for s in steps if s["name"] == name))
            SHOW[name](flow["results"][name])

    if st.session_state.get("flow_error"):
        st.error(st.session_state.flow_error)
    if flow.get("message"):
        st.info(flow["message"])

    if auto_running:
        with st.spinner(f"Step {current_index + 1} of {len(steps)}: {SPINNER.get(current, 'Working...')}"):
            call_flow("auto_step")
        state = st.session_state.flow
        if st.session_state.get("flow_error") or state.get("auto_stopped") \
                or state["current_step"] == current:
            st.session_state.pop("auto_running", None)  # failed: the stage's form is shown
        st.rerun()

    ask = flow["ask"]
    with st.container(border=True):
        st.subheader(f"Step {current_index + 1}: {ask['title']}")
        st.caption(ask["description"])
        # With a parameters panel, the recommendation is drawn inside it instead.
        if not any(f.get("panel") for f in ask["fields"]):
            show_recommendation(ask)
        values, upload = render_fields(ask)
        clicked = st.button(ask["submit_label"], type="primary")

    if clicked:
        auto = current == "source" and bool(values.get("auto_run"))
        with st.spinner(SPINNER.get(current, "Working...")):
            call_flow("submit", step=current, params=values, upload=upload, stepwise=auto)
        if auto and not st.session_state.get("flow_error") \
                and st.session_state.flow["current_step"] != "source":
            st.session_state.auto_running = True
        st.rerun()

    # The retrieval answer goes under its question box; ask again as often as you like.
    if current == "retrieval" and "retrieval" in flow["results"]:
        st.markdown(f"#### Results for: {flow['results']['retrieval']['query']}")
        show_retrieval(flow["results"]["retrieval"])
