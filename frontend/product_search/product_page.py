"""
Product page of the Streamlit UI (app.py routes to it at /product): a POC of product
search with agents (agent/product/), over the 200 products in MongoDB.

Every search goes to the 🧭 product orchestrator (POST /products/agents). It reads the
limits in the request ("under $40", "in stock"), plans which search agents run, and
runs them in parallel or one after another; the 🤝 consensus agent merges their
results and the 🛟 fallback agent explains when nothing is found.

    🧭 Auto          the orchestrator picks the one agent that fits the request
    🔤 📊 🧠 ⚖️ 🤖   one search agent: keyword, BM25, semantic, hybrid, LLM search
    🔀 Compare all   every agent, ⚡ in parallel, ➡️ in sequence, or 🆚 both (to time them)

Layout:
    left sidebar   categories, filters and the keyword threshold
    main column    technique, execution, model, the request; then the plan, the results
                   (cards, or a table with one column per agent) and the agents' timeline
    right column   time per agent (and parallel vs sequential when both ran)
"""

from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st

from utils.page_header import title_bar
from utils.api_client import API_URL, error_detail
from utils.formatting import fmt_seconds, money

ALL = "All categories"
LOW_STOCK = 10  # quantities below this are shown as "low stock"
MODES = {
    "auto": ("🧭 Auto", "The orchestrator reads the request and sends it to the one agent that fits best."),
    "keyword": ("🔤 Keyword", "Keyword agent: exact words only."),
    "bm25": ("📊 BM25", "BM25 agent: rare, specific words count more."),
    "semantic": ("🧠 Semantic", "Semantic agent: matches by meaning (embeddings in FAISS)."),
    "hybrid": ("⚖️ Hybrid", "Hybrid agent: keywords and meaning together."),
    "llm": ("🤖 LLM search", "LLM search agent: picks with reasons, keeping limits like “under $40”."),
    "compare": ("🔀 Compare all", "Every agent on the same request; the consensus agent merges them."),
}
EXECUTIONS = {"parallel": "⚡ Parallel", "sequential": "➡️ Sequential", "both": "🆚 Both (benchmark)"}
AGENT_LABELS = {"keyword": "🔤 Keyword", "bm25": "📊 BM25", "semantic": "🧠 Semantic",
                "hybrid": "⚖️ Hybrid", "llm": "🤖 LLM"}
KIND_COLORS = {"Orchestrator": "#2a78d6", "Search agent": "#eb6834", "LLM agent": "#1baf7a",
               "Consensus / eval / fallback": "#eda100"}
AUTO = "auto"


try:
    response = requests.get(f"{API_URL}/products/categories", timeout=10)
except requests.RequestException:
    st.error(f"Cannot reach the API at {API_URL}. Start it with: make api")
    st.stop()
if not response.ok:
    st.error(f"Cannot load categories from MongoDB: {error_detail(response)}")
    st.stop()
catalog = response.json()
counts = {row["name"]: row["count"] for row in catalog["categories"]}


@st.cache_data(ttl=60, show_spinner=False)
def llm_models():
    try:
        return requests.get(f"{API_URL}/rag/ask", timeout=10).json().get("models", [])
    except (requests.RequestException, ValueError):
        return []


# ---- Left panel: categories, filters, threshold.
with st.sidebar:
    st.header("Categories")
    category = st.radio("Category", [ALL] + list(counts), label_visibility="collapsed",
                        format_func=lambda n: f"{n} ({catalog['total'] if n == ALL else counts[n]})",
                        key="product_category")
    with st.expander("Filters", expanded=True):
        col_min, col_max = st.columns(2)
        min_price = col_min.number_input("Min price ($)", min_value=0.0, value=0.0, step=10.0)
        max_price = col_max.number_input("Max price ($)", min_value=0.0, value=500.0, step=10.0)
        top_k = st.number_input("Top K results", min_value=1, max_value=20, value=5, step=1)
    with st.expander("Keyword threshold"):
        min_score = st.slider("Min match score", 0.0, 1.0, 0.10, 0.01,
                              help="Keyword agent: products scoring below this are not shown.")

main, right = st.columns([2, 1])

with main:
    title_bar("🛍️ Product search", "Search agents on 200 products: an orchestrator routes, agents run "
              "in parallel or in sequence", current="product_search/product_page.py")
    mode = st.segmented_control("Technique", list(MODES), format_func=lambda m: MODES[m][0],
                                default="compare", required=True, key="product_mode",
                                label_visibility="collapsed")
    st.caption(MODES[mode][1])

    execution, allow_llm = "parallel", mode == "llm"
    if mode == "compare":
        cols = st.columns([2, 1], vertical_alignment="center")
        execution = cols[0].segmented_control("Execution", list(EXECUTIONS), format_func=EXECUTIONS.get,
                                              default="parallel", required=True, key="product_execution",
                                              help="Parallel: every agent at once. Sequential: one after "
                                                   "another. Both: runs the search twice to time them.")
        allow_llm = cols[1].checkbox("Include 🤖 LLM agent", value=True, key="product_allow_llm",
                                     help="Adds an LLM call (a few seconds, a fraction of a cent).")
    elif mode == "auto":
        allow_llm = st.checkbox("Let the orchestrator use an LLM", value=True, key="product_auto_llm",
                                help="To choose the agent (a lite model), and to allow the LLM search agent.")
    model = None
    if allow_llm and mode in ("llm", "compare", "auto"):
        models = [m for m in llm_models() if m["available"]]
        names = {m["id"]: f"{m['name']} · {m['tier']}" for m in models}
        model = st.selectbox("LLM search model", [AUTO] + list(names), key="product_model",
                             format_func=lambda m: "🤖 Auto model routing" if m == AUTO else names[m])

    def request_search():
        st.session_state.product_run = True

    query = st.text_input("What are you looking for? (press Enter or click Search)",
                          placeholder="comfy sneakers for jogging under $100", key="product_query",
                          on_change=request_search)
    st.button("Search", type="primary", on_click=request_search)

    payload = {"query": query.strip(), "category": None if category == ALL else category,
               "min_price": float(min_price), "max_price": float(max_price), "top_k": int(top_k),
               "min_score": float(min_score), "mode": mode, "allow_llm": allow_llm, "model": model}
    if st.session_state.pop("product_run", False):
        if not payload["query"]:
            st.warning("Type what you're looking for, then click Search.")
        else:
            runs, pinned = {}, payload["model"]
            for ex in (["parallel", "sequential"] if execution == "both" else [execution]):
                with st.spinner(f"🧭 Orchestrator planning; agents running {ex}ly..."):
                    try:
                        response = requests.post(f"{API_URL}/products/agents", timeout=300,
                                                 json={**payload, "execution": ex, "model": pinned})
                    except requests.RequestException as exc:
                        st.error(f"Search failed: {exc}")
                        st.stop()
                if not response.ok:
                    st.error(error_detail(response))
                    st.stop()
                runs[ex] = response.json()
                # Benchmark: the second run uses the same LLM model, so the comparison is fair.
                llm_run = next((a for a in runs[ex]["agents"] if a["technique"] == "llm"), None)
                if llm_run and (llm_run.get("llm") or {}).get("model"):
                    pinned = llm_run["llm"]["model"]
            st.session_state.product_result = {"payload": {**payload, "execution": execution},
                                               "runs": runs, "time": datetime.now().strftime("%H:%M:%S")}

    last = st.session_state.get("product_result") if payload["query"] else None
    if last and last["payload"]["mode"] != mode:
        last = None  # results of another technique: search again
    if last:
        used = last["payload"]
        st.caption(f"{used['category'] or ALL} · \\${used['min_price']:.0f}–\\${used['max_price']:.0f} · "
                   f"top {used['top_k']} · updated {last['time']}"
                   + (" · ↻ settings changed: click **Search** to update"
                      if used != {**payload, "execution": execution} else ""))


def stock_line(item):
    stock = item["stock"]
    if stock == 0:
        return ":red[out of stock]"
    return f":orange[{stock} · low stock]" if stock < LOW_STOCK else f":green[{stock} in stock]"


def plan_line(data):
    plan = data["plan"]
    agents = " + ".join(AGENT_LABELS[a] for a in plan["agents"])
    limits = plan.get("constraints") or {}
    shown = [f"max \\${limits['max_price']:.0f}" if "max_price" in limits else "",
             f"min \\${limits['min_price']:.0f}" if "min_price" in limits else "",
             "in stock" if limits.get("in_stock") else ""]
    shown = [s for s in shown if s]
    how = {"parallel": "⚡ in parallel", "sequential": "➡️ in sequence", "single": "", "none": ""}[plan["execution"]]
    intent = {"product": "a product request", "unavailable": "a product we don't sell",
              "smalltalk": "small talk", "off_topic": "not about our products"}.get(plan.get("intent"), "")
    understood = (f"🧭 **Orchestrator** understood {intent}"
                  + (f" · {', '.join(plan['item_types'])}" if plan.get("item_types") else "")
                  + f" ({money(plan.get('decided_by', 'rules'))})")
    if not plan["agents"]:
        return understood + " → 🛟 fallback agent"
    return (understood + f" → {agents} {how}"
            + (f" · searched as “{money(plan['search_query'])}” with {', '.join(shown)} applied"
               if shown else ""))


def llm_line(llm):
    if not llm or not llm.get("called"):
        return None
    if llm.get("error"):
        return f"🤖 {money(llm['note'])}"
    route = "auto routing" if llm.get("mode") == "auto" else "your pick"
    return (f"🤖 **{llm['name']}** ({route}) · understood: {money(llm.get('understood') or '—')}"
            + (f" · \\${llm['cost']:.5f}" if llm.get("cost") else ""))


def product_card(item, rank):
    p = item["product"]
    with st.container(border=True):
        head, quantity, price = st.columns([3, 1.3, 1])
        head.markdown(f"**{rank}. {p['title']}**")
        quantity.markdown(stock_line(p))
        price.markdown(f"**${p['price']:.2f}**")
        if item.get("reason"):
            st.markdown(money(f"💡 {item['reason']}"))
        if item.get("votes"):
            st.caption(f"🤝 Found by {len(item['votes'])} agent(s): {', '.join(item['votes'])}")
        st.caption(f"{p['category']} · {p['brand']} · {p['product_id']} · ⭐ {p['rating']}")
        st.markdown("\n".join(f"- {bullet}" for bullet in p["bullets"]))


def kind_of(agent):
    if agent == "llm_agent":
        return "LLM agent"
    if agent.endswith("orchestrator_agent"):
        return "Orchestrator"
    if agent in ("consensus_agent", "product_fallback_agent", "eval_agent"):
        return "Consensus / eval / fallback"
    return "Search agent"


def timeline(data, title):
    """Every agent as a bar from its start to its end: overlap = parallel, a staircase = sequence."""
    names = {"product_orchestrator_agent": "🧭 Orchestrator", "consensus_agent": "🤝 Consensus",
             "eval_agent": "🧪 Eval", "product_fallback_agent": "🛟 Fallback", **{f"{k}_agent": v for k, v in AGENT_LABELS.items()}}
    rows = [{"Agent": f"{i + 1}. {names.get(t['agent'], t['agent'])}", "Kind": kind_of(t["agent"]),
             "from": t["started"], "to": max(t["ended"], t["started"] + 0.004), "seconds": t["seconds"]}
            for i, t in enumerate(data["trace"])]
    frame = pd.DataFrame(rows)
    frame["label"] = frame["seconds"].map(fmt_seconds)
    base = alt.Chart(frame, title=title).encode(y=alt.Y("Agent:N", sort=None, title=None))
    bars = base.mark_bar(cornerRadius=3, height=14).encode(
        x=alt.X("from:Q", title="Seconds from the request"), x2="to:Q",
        color=alt.Color("Kind:N", scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Agent:N", alt.Tooltip("from:Q", title="Start (s)", format=".3f"),
                 alt.Tooltip("seconds:Q", title="Took (s)", format=".3f")])
    labels = base.mark_text(align="left", dx=4, fontSize=11, color="#555").encode(x="to:Q", text="label:N")
    st.altair_chart(bars + labels, width="stretch", height=30 * len(rows) + 110)
    t = data["timing"]
    st.caption(f"Wall time **{fmt_seconds(t['wall_seconds'])}** · agents' own time added up "
               f"**{fmt_seconds(t['agents_seconds'])}** · speed-up **{t['speedup']}×**")


if last:
    runs = last["runs"]
    data = runs.get("parallel") or runs.get("sequential")
    with main:
        st.markdown(plan_line(data))
        evaluation = data.get("evaluation") or {}
        removed_ids = {r["id"] for r in evaluation.get("removed", [])}
        if evaluation.get("checked"):
            st.caption(f"🧪 **Eval agent** ({money(evaluation['method'])}) kept **{evaluation['passed']} of "
                       f"{evaluation['checked']}** products that fit the request"
                       + (", removed the rest" if removed_ids else ""))
            if evaluation.get("removed"):
                with st.expander(f"🧪 Removed by the eval agent ({len(evaluation['removed'])})"):
                    st.markdown("\n".join(f"- **{r['title']}**: {money(r['why'])}" for r in evaluation["removed"]))
        if fallback := data.get("fallback"):
            with st.container(border=True):
                st.markdown(f"**🛟 {money(fallback['message'])}**")
                st.markdown("\n".join(f"- {money(tip)}" for tip in fallback["tips"]))
        llm_run = next((a for a in data["agents"] if a["technique"] == "llm"), None)
        if llm_run and (line := llm_line(llm_run.get("llm"))):
            st.caption(line)
        for a in data["agents"]:
            if a.get("error"):
                st.caption(f"⚠️ {a['title']}: {a['error']}")

        if data["plan"]["mode"] != "compare":  # one agent: product cards
            for rank, item in enumerate((data.get("consensus") or {}).get("results", []), 1):
                product_card(item, rank)
        elif data["consensus"]["results"] or any(a["results"] for a in data["agents"]):  # compare: a column per agent
            consensus = data["consensus"]["results"]
            columns = {"🤝 Consensus": [f"{c['product']['title']} ({len(c['votes'])}/{len(data['agents'])})"
                                       for c in consensus]}
            for a in data["agents"]:  # ✓ = the eval agent kept it, ✗ = it removed it
                columns[AGENT_LABELS[a["technique"]]] = [
                    ("✗ " if r["product"]["product_id"] in removed_ids else "✓ ")
                    + f"{r['product']['title']} (${r['product']['price']:.0f})" for r in a["results"]]
            depth = max(len(v) for v in columns.values())
            table = pd.DataFrame({k: v + ["—"] * (depth - len(v)) for k, v in columns.items()},
                                 index=pd.RangeIndex(1, depth + 1, name="Rank"))
            st.dataframe(table, width="stretch")
            with st.expander("🤝 Consensus products"):
                for rank, item in enumerate(consensus, 1):
                    product_card(item, rank)

        st.markdown("##### ⏱️ Agents timeline")
        if len(runs) == 2:
            timeline(runs["parallel"], "⚡ Parallel")
            timeline(runs["sequential"], "➡️ Sequential")
        else:
            timeline(data, {"single": "Single agent", "none": "No search: answered by the fallback agent"}
                     .get(data["plan"]["execution"]) or EXECUTIONS[data["plan"]["execution"]])

    with right:
        if len(runs) == 2:
            st.subheader("🆚 Parallel vs sequential")
            p, s = runs["parallel"]["timing"], runs["sequential"]["timing"]
            cols = st.columns(2)
            cols[0].metric("⚡ Parallel", fmt_seconds(p["wall_seconds"]))
            cols[1].metric("➡️ Sequential", fmt_seconds(s["wall_seconds"]),
                           delta=f"{s['wall_seconds'] - p['wall_seconds']:+.2f} s", delta_color="inverse")
            st.caption(f"Speed-up within each run: ⚡ **{p['speedup']}×** vs ➡️ **{s['speedup']}×** "
                       "(agents' time ÷ wall time). Parallel lasts about as long as its slowest agent, "
                       "sequential the sum of all: the gain is big when several agents are slow, small "
                       "when one (the LLM) dominates. Both runs use the same LLM model, but its reply "
                       "time still varies from call to call.")
        st.subheader("⏱️ Time per agent")
        for label, run in runs.items():
            if len(runs) == 2:
                st.caption(EXECUTIONS[label])
            per_agent = (run.get("evaluation") or {}).get("per_agent", {})
            st.table([{"Agent": a["title"], "Start": f"{a['started']:.2f} s", "Time": fmt_seconds(a["seconds"]),
                       "Found": len(a["results"]),
                       "Precision": (f"{per_agent[a['technique']]['precision']:.0%}"
                                     if (per_agent.get(a["technique"]) or {}).get("precision") is not None else "—")}
                      for a in run["agents"]])
        if data.get("evaluation"):
            st.caption("Precision = the agent's products the 🧪 eval agent kept ÷ all it returned.")
        if (cost := data["timing"].get("cost")):
            st.caption(f"LLM cost of this search: ${cost:.5f}")
