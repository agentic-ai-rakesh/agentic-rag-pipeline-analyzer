"""
Pipeline Watch (app.py routes to it at /watch): what the pipelines did, from their
LangSmith traces, read through the API (GET /watch/status, /watch/runs, /watch/trace;
backend/lang_smith/tracing.py records them, backend/lang_smith/watch_data.py reads them back).

Tabs:
    📊 Overview    messages, stage runs, errors, time and LLM cost; messages and their
                   time over the period; where the time goes (per agent)
    ⚙️ Stages      one tab per pipeline stage: runs, typical and slowest time, a time
                   chart and its last runs with their result
    🧭 Agents      time per agent, and the steps inside the RAG agents
    🤖 LLM calls   calls, tokens, cost and time per model
    🔎 Traces      the latest messages; pick one to see its timeline
"""

from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st

from utils.page_header import title_bar
from utils.api_client import API_URL, error_detail
from utils.formatting import fmt_seconds


BLUE = "#2a78d6"  # one series: one hue
KIND_COLORS = {"Agent": "#2a78d6", "LLM call": "#eb6834", "RAG step": "#1baf7a", "Stage": "#eda100"}
WINDOWS = {"Last hour": 1, "Last 24 hours": 24, "Last 7 days": 24 * 7, "Last 30 days": 24 * 30}

title_bar("📈 Pipeline Watch", "LangSmith traces of the pipeline: stages, agents and LLM calls.",
          current="lang_smith/watch_page.py")


def api_get(path, **params):
    response = requests.get(f"{API_URL}{path}", params=params, timeout=60)
    if not response.ok:
        raise RuntimeError(error_detail(response))
    return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def watch_status():
    return api_get("/watch/status")


try:
    status = watch_status()
except (requests.RequestException, RuntimeError) as exc:
    st.error(f"Cannot reach the API at {API_URL}: {exc}. Start it with: make api")
    st.stop()
AGENTS, STAGES = status["agents"], status["stages"]

if not status["enabled"]:
    st.info("Tracing is off. Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env, restart the "
            "app (make run), then use the pipeline: its runs appear here.")
    st.stop()


@st.cache_data(ttl=30, show_spinner=False)
def load(hours):
    return api_get("/watch/runs", hours=hours)


def trace_runs(trace_id, run_id=None):
    data = api_get(f"/watch/trace/{trace_id}", **({"run_id": run_id} if run_id else {}))
    for row in data["runs"]:
        row["start"] = pd.to_datetime(row["start"], utc=True) if row.get("start") else None
    return data


def project_url():
    return status.get("url")


controls = st.columns([1.4, 1, 1, 3], vertical_alignment="bottom")
window = controls[0].selectbox("Period", list(WINDOWS), index=1, key="watch_window")
if controls[1].button("↻ Refresh", width="stretch"):
    load.clear()
if controls[2].button("🗑️ Delete", width="stretch", key="watch_delete",
                      help="Delete all Pipeline Watch data (every trace in the LangSmith project)"):
    st.session_state.watch_confirm_delete = True
if url := project_url():
    controls[3].markdown(f"[Open **{status['project']}** in LangSmith ↗]({url})")

# Delete every trace, after a confirmation. LangSmith can't delete single runs, so the
# whole project goes; the next traced run creates it again.
if st.session_state.get("watch_confirm_delete"):
    with st.container(border=True):
        st.error(f"Delete **all Pipeline Watch data**: the LangSmith project **{status['project']}** "
                 "and every trace in it (messages, stages, agents, RAG runs, LLM calls), for every "
                 "period, not only the one shown. This can't be undone. New questions and stages "
                 "are traced again from scratch.")
        yes_col, no_col, _ = st.columns([1, 1, 3])
        if yes_col.button("Yes, delete all", type="primary", key="watch_delete_yes", width="stretch"):
            st.session_state.pop("watch_confirm_delete", None)
            try:
                response = requests.delete(f"{API_URL}/watch/runs", params={"confirm": "true"}, timeout=60)
                if response.ok:
                    st.session_state.watch_deleted = response.json()["message"]
                else:
                    st.session_state.watch_delete_error = error_detail(response)
            except requests.RequestException as exc:
                st.session_state.watch_delete_error = str(exc)
            load.clear()
            watch_status.clear()
            st.rerun()
        if no_col.button("Cancel", key="watch_delete_no", width="stretch"):
            st.session_state.pop("watch_confirm_delete", None)
            st.rerun()
if done := st.session_state.pop("watch_deleted", None):
    st.toast(f"🗑️ {done}")
if failed := st.session_state.pop("watch_delete_error", None):
    st.error(f"Not deleted: {failed}")
hours = WINDOWS[window]
try:
    with st.spinner("Reading traces from LangSmith..."):
        data = load(hours)
except Exception as exc:
    st.error(f"Couldn't read from LangSmith: {exc}")
    st.stop()

frames = {name: pd.DataFrame(rows) for name, rows in data.items()}
offset = datetime.now().astimezone().utcoffset()  # LangSmith times are UTC: show local time
for frame in frames.values():
    if not frame.empty:
        frame["start"] = pd.to_datetime(frame["start"], utc=True).dt.tz_localize(None) + offset
bucket = "h" if hours <= 24 else "D"


def time_chart(frame, title, value="seconds", how="median", y_title="Seconds"):
    """One series over time: a bar per hour (or day). Hover a bar for its value."""
    grouped = frame.set_index("start").resample(bucket)[value]
    series = (grouped.count() if how == "count" else grouped.median()).reset_index()
    series.columns = ["time", "value"]
    series = series.dropna()
    series["label"] = series["time"].dt.strftime("%d %b %H:00" if bucket == "h" else "%d %b")
    chart = alt.Chart(series, title=title).mark_bar(color=BLUE, cornerRadiusEnd=4, size=18).encode(
        x=alt.X("label:O", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(gridOpacity=0.4)),
        tooltip=[alt.Tooltip("label:O", title="From"), alt.Tooltip("value:Q", title=y_title, format=",.2f")])
    st.altair_chart(chart, width="stretch", height=220)


def bar_chart(frame, label, value, title, x_title="Seconds"):
    """One series, one bar per category (sorted), with a hover tooltip."""
    chart = alt.Chart(frame, title=title).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None),
        x=alt.X(f"{value}:Q", title=x_title, axis=alt.Axis(gridOpacity=0.4)),
        tooltip=[alt.Tooltip(f"{label}:N", title=" "), alt.Tooltip(f"{value}:Q", title=x_title, format=",.3f")])
    st.altair_chart(chart, width="stretch", height=34 * len(frame) + 110)  # rows + title, axis


messages, stages, agents, rag, llm = (frames[k] for k in ("messages", "stages", "agents", "rag", "llm"))
tabs = st.tabs(["📊 Overview", "⚙️ Stages", "🧭 Agents", "🤖 LLM calls", "🔎 Traces"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    everything = [f for f in (messages, stages) if not f.empty]
    errors = sum(int((f["status"] == "error").sum()) for f in everything)
    runs = sum(len(f) for f in everything)
    cards = st.columns(5)
    cards[0].metric("Messages", len(messages), help="Questions and documents sent on Query/Prompt")
    cards[1].metric("Stage runs", len(stages), help="Pipeline stages run on either page")
    cards[2].metric("Errors", errors, help=f"{errors / runs:.0%} of runs" if runs else None)
    cards[3].metric("Typical message time",
                    fmt_seconds(messages["seconds"].median()) if not messages.empty else "—",
                    help="Median, from the message to the reply")
    cards[4].metric("LLM cost", f"${llm['cost'].sum():.4f}" if not llm.empty else "$0",
                    help=f"{int(llm['tokens'].sum()):,} tokens" if not llm.empty else None)
    if messages.empty:
        st.info("No messages in this period yet. Ask something on Query/Prompt.")
    else:
        left, right_col = st.columns(2)
        with left:
            time_chart(messages, f"Messages per {'hour' if bucket == 'h' else 'day'}", how="count",
                       y_title="Messages")
        with right_col:
            time_chart(messages, "Typical message time", y_title="Seconds (median)")
    if not agents.empty:
        where = (agents.assign(agent=agents["name"].map(AGENTS))
                 .groupby("agent")["seconds"].sum().reset_index())
        bar_chart(where, "agent", "seconds", "Where the time goes: total seconds per agent")

# ---------------------------------------------------------------- stages
with tabs[1]:
    if stages.empty:
        st.info("No stage runs in this period. Run the RAG Pipeline Analyzer, or add a document "
                "on Query/Prompt.")
    else:
        stages["stage"] = stages["metadata"].map(lambda m: m.get("stage")).fillna(
            stages["name"].str.replace("stage:", "", regex=False))
        stage_tabs = st.tabs(list(STAGES.values()))
        for key, tab in zip(STAGES, stage_tabs):
            with tab:
                runs_ = stages[stages["stage"] == key].sort_values("start")
                if runs_.empty:
                    st.caption("No runs of this stage in this period.")
                    continue
                cols = st.columns(4)
                cols[0].metric("Runs", len(runs_))
                cols[1].metric("Typical time", fmt_seconds(runs_["seconds"].median()), help="Median")
                cols[2].metric("Slowest", fmt_seconds(runs_["seconds"].max()))
                cols[3].metric("Errors", int((runs_["status"] == "error").sum()))
                chart = alt.Chart(runs_.assign(run=range(1, len(runs_) + 1)), title="Time of each run").mark_bar(
                    color=BLUE, cornerRadiusEnd=4, size=22).encode(
                    x=alt.X("run:O", title="Run (oldest → newest)", axis=alt.Axis(labels=len(runs_) <= 30)),
                    y=alt.Y("seconds:Q", title="Seconds", axis=alt.Axis(gridOpacity=0.4)),
                    tooltip=[alt.Tooltip("start:T", title="When", format="%d %b %H:%M:%S"),
                             alt.Tooltip("seconds:Q", title="Seconds", format=",.3f")])
                st.altair_chart(chart, width="stretch", height=200)
                last = runs_.sort_values("start", ascending=False).head(10)
                st.dataframe(pd.DataFrame({
                    "When": last["start"].dt.strftime("%d %b %H:%M"),
                    "Time": last["seconds"].map(fmt_seconds),
                    "Result": last.apply(lambda r: r["outputs"].get("summary") or r["error"] or "", axis=1),
                    "Run by": last["metadata"].map(lambda m: "recommended values" if m.get("auto") else "you"),
                }), hide_index=True, width="stretch")

# ---------------------------------------------------------------- agents
with tabs[2]:
    if agents.empty:
        st.info("No agent runs in this period. Ask something on Query/Prompt.")
    else:
        table = (agents.assign(Agent=agents["name"].map(AGENTS))
                 .groupby("Agent").agg(Runs=("seconds", "size"), typical=("seconds", "median"),
                                      slowest=("seconds", "max"),
                                      Errors=("status", lambda s: int((s == "error").sum())))
                 .reset_index())
        bar_chart(table.rename(columns={"typical": "seconds"}), "Agent", "seconds",
                  "Typical time per agent (median)")
        st.dataframe(table.assign(**{"Typical": table["typical"].map(fmt_seconds),
                                     "Slowest": table["slowest"].map(fmt_seconds)})
                     [["Agent", "Runs", "Typical", "Slowest", "Errors"]], hide_index=True, width="stretch")
    if not rag.empty:
        steps = [s for out in rag["outputs"] for s in (out.get("steps") or [])]
        if steps:
            inside = pd.DataFrame(steps).groupby("step")["seconds"].mean().reset_index()
            bar_chart(inside, "step", "seconds", "Inside the RAG agents: average seconds per step")

# ---------------------------------------------------------------- LLM calls
with tabs[3]:
    if llm.empty:
        st.info("No LLM calls in this period.")
    else:
        llm["model"] = llm["metadata"].map(lambda m: m.get("model_id")).fillna(
            llm["name"].str.replace("llm:", "", regex=False))
        by_model = llm.groupby("model").agg(Calls=("seconds", "size"), Tokens=("tokens", "sum"),
                                           cost=("cost", "sum"), typical=("seconds", "median")).reset_index()
        bar_chart(by_model, "model", "cost", "LLM cost per model", x_title="US$")
        st.dataframe(by_model.assign(**{"Cost": by_model["cost"].map(lambda c: f"${c:.5f}"),
                                        "Typical time": by_model["typical"].map(fmt_seconds)})
                     [["model", "Calls", "Tokens", "Cost", "Typical time"]].rename(columns={"model": "Model"}),
                     hide_index=True, width="stretch")

# ---------------------------------------------------------------- traces
with tabs[4]:
    if messages.empty:
        st.info("No messages in this period.")
    else:
        recent = messages.sort_values("start", ascending=False).head(20).reset_index(drop=True)
        recent["message"] = recent["inputs"].map(lambda i: ((i.get("request") or {}).get("query") or "")[:80])
        st.dataframe(pd.DataFrame({
            "When": recent["start"].dt.strftime("%d %b %H:%M"), "Message": recent["message"],
            "Time": recent["seconds"].map(fmt_seconds), "Tokens": recent["tokens"],
            "Cost": recent["cost"].map(lambda c: f"${c:.5f}"),
            "Status": recent["status"].map(lambda s: "⛔ error" if s == "error" else "✅ ok")}),
            hide_index=True, width="stretch")
        pick = st.selectbox("Timeline of", recent.index,
                            format_func=lambda i: f"{recent.loc[i, 'start']:%d %b %H:%M} · {recent.loc[i, 'message']}")
        rows = trace_runs(recent.loc[pick, "trace_id"])["runs"]
        kinds = {**{n: "Agent" for n in AGENTS}, "rag_ask": "RAG step"}
        shown = [r for r in rows if r["seconds"] is not None and (
            r["name"] in kinds or r["name"].startswith(("llm:", "stage:")))]
        if shown:
            t0 = min(r["start"] for r in shown)
            timeline = pd.DataFrame([{
                "Run": f"{i + 1:02d} {AGENTS.get(r['name'], r['name'])}",
                "Kind": kinds.get(r["name"], "LLM call" if r["name"].startswith("llm:") else "Stage"),
                "from": (r["start"] - t0).total_seconds(),
                "to": (r["start"] - t0).total_seconds() + r["seconds"], "seconds": r["seconds"]}
                for i, r in enumerate(shown)])
            chart = alt.Chart(timeline, title="Timeline (seconds from the message)").mark_bar(
                cornerRadius=3, height=14).encode(
                y=alt.Y("Run:N", sort=None, title=None),
                x=alt.X("from:Q", title="Seconds"), x2="to:Q",
                color=alt.Color("Kind:N", scale=alt.Scale(domain=list(KIND_COLORS),
                                                          range=list(KIND_COLORS.values())),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Run:N", "Kind:N", alt.Tooltip("seconds:Q", title="Seconds", format=",.3f")])
            st.altair_chart(chart, width="stretch", height=34 * len(timeline) + 150)  # rows + title, legend, axis
        if st.button("Open this trace in LangSmith ↗"):
            if url := trace_runs(recent.loc[pick, "trace_id"], recent.loc[pick, "id"])["url"]:
                st.markdown(f"[Open in LangSmith ↗]({url})")
