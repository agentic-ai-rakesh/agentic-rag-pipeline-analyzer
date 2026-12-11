"""
The analyzer's flow (POST /rag/flow): describe the current stage, submit a stage,
auto-run, go back to a stage, apply the best settings; the recommendations; and
saving a finished pipeline (<index>.pipeline.json) for the Query/Prompt page.
"""

import json
import time
from pathlib import Path

from lang_smith import tracing
from rag_pipeline import main_rag
from rag_pipeline.analyzer import advisor
from rag_pipeline.utils import vector_store
from rag_pipeline.utils.loaders import LoaderError
from rag_pipeline.analyzer.forms import resolve_params
from rag_pipeline.analyzer.forms import with_previous
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.analyzer.stages import ASK, DESCRIPTIONS, RUN

from rag_pipeline.analyzer.stages.source import finish_loaded_index, run_source
from rag_pipeline.analyzer.stages.vector_store import default_index_name
from rag_pipeline.analyzer.session import STEP_DATA
from rag_pipeline.analyzer.session import STEP_NAMES
from rag_pipeline.analyzer.session import STEP_TITLES

# ---------------------------------------------------------------- recommendations

def recommend(session, step):
    """The advisor's recommendation for `step`, or None if it can't make one."""
    try:
        if step == "source":
            library = sorted(pdf.name for pdf in main_rag.PDF_FOLDER.glob("*.pdf"))
            return advisor.recommend_source(session, library)
        return getattr(advisor, f"recommend_{step}")(session)
    except Exception as exc:  # advice must never block the flow
        return {"values": {}, "reasons": [], "signals": {}, "notes": [f"No recommendation: {exc}"]}

def _apply_recommendation(fields, rec, previous):
    """Recommended values become the defaults (unless the user already chose) and are marked."""
    values = rec["values"]
    for item in fields:
        name = item["name"]
        if name not in values:
            continue
        item["recommended"] = values[name]
        for option in item.get("options", []):
            chosen = values[name] if isinstance(values[name], list) else [values[name]]
            option["recommended"] = option["value"] in chosen
        if name in previous:
            continue
        item["default"] = values[name]
        if item.get("default_by"):  # e.g. chunk size: the recommended method gets the recommended size
            (other, defaults), = item["default_by"].items()
            if other in values:
                item["default_by"] = {other: {**defaults, values[other]: values[name]}}
    return fields

# ---------------------------------------------------------------- flow API

def describe(session, ran=None, message=""):
    """The full flow state: what the API returns after every action."""
    current = STEP_NAMES[session.current]
    steps = []
    for i, name in enumerate(STEP_NAMES):
        if i == session.current:
            status = "current"
        elif name in session.results:
            status = "done"
        else:
            status = "pending"
        steps.append({"name": name, "title": STEP_TITLES[name], "status": status,
                      "summary": session.summaries.get(name, ""),
                      # the values the user selected when this stage last ran
                      "params": session.params.get(name) if name in session.results else None,
                      "auto": name in session.auto_steps,
                      **session.timings.get(name, {})})
    previous = session.params.get(current, {})
    rec = recommend(session, current)
    fields = _apply_recommendation(with_previous(ASK[current](session), previous), rec, previous)
    if current == "retrieval":  # always start with an empty question box
        for item in fields:
            if item["name"] == "query":
                item["default"] = ""
    # The form is ready (recommendation included): the user's input time starts now,
    # so server work such as loading guardrail engines isn't counted as their time.
    session.asked_at.setdefault(current, time.time())
    return {
        "session_id": session.id,
        "current_step": current,
        "steps": steps,
        "ask": {
            "step": current,
            "title": STEP_TITLES[current],
            "description": DESCRIPTIONS[current],
            "fields": fields,
            # How the recommended values were chosen: shown highlighted in the UI.
            "recommendation": rec,
            "submit_label": {"source": "Load document", "vector_store": "Build index",
                             "retrieval": "Search"}.get(
                current, f"Run {STEP_TITLES[current].lower()}"),
        },
        "ran": ran,  # the stage just processed by this call, if any
        "result": session.results.get(ran) if ran else None,
        "results": session.results,
        "history": session.history,
        "timing": {
            "waiting_seconds": round(time.time() - session.asked_at[current], 1),
            "total_input_seconds": round(sum(t["total_input_seconds"] for t in session.timings.values()), 1),
            "total_processing_seconds": round(
                sum(t["total_processing_seconds"] for t in session.timings.values()), 3),
        },
        "message": message,
    }

def submit(session, step, params, upload=None, respond=True, auto=False, chain=True):
    """
    Process `step` with the user's params, then move to the next stage.
    `chain=False`: a source with auto_run does not run the other stages here; the UI then
    calls auto_step once per stage, so it can show each one running.
    """
    if step not in STEP_NAMES:
        raise FlowError(f"Unknown step {step!r}; steps are: {', '.join(STEP_NAMES)}.")
    index = STEP_NAMES.index(step)
    if index > session.current:
        raise FlowError(f"Finish {STEP_TITLES[STEP_NAMES[session.current]]} first.")

    # User input time: from when this stage's form was shown until now.
    submitted = time.time()
    input_seconds = submitted - session.asked_at.get(step, submitted)

    # Missing fields take the same defaults the form showed: the recommendation.
    fields = _apply_recommendation(ASK[step](session), recommend(session, step), {})
    values = resolve_params(fields, params)
    started = time.time()
    # Traced in LangSmith as stage:<step> (tracing.py): settings in, a short summary out.
    traced_values = {k: v for k, v in values.items() if k not in ("file", "query", "questions")}
    with tracing.span(f"stage:{step}", inputs={"settings": traced_values},
                      metadata={"stage": step, "flow": session.id[:8], "auto": auto},
                      tags=["stage", step]) as run:
        try:
            if step == "source":
                result, summary = run_source(session, values, upload)
            else:
                result, summary = RUN[step](session, dict(values))
        except LoaderError as exc:
            raise FlowError(str(exc)) from exc
        processing_seconds = time.time() - started
        run.end(outputs={"summary": summary, "seconds": round(processing_seconds, 3)})
    # A failed run raised above, so the input clock keeps running until a run succeeds.
    session.asked_at.pop(step, None)

    # Re-running an earlier stage invalidates the stages built on it.
    if step != "retrieval":
        for later in STEP_NAMES[index + 1:]:
            session.results.pop(later, None)
            session.summaries.pop(later, None)
            session.timings.pop(later, None)
            session.asked_at.pop(later, None)
            session.auto_steps.discard(later)
            for key in STEP_DATA[later]:
                session.data.pop(key, None)
        if index < STEP_NAMES.index("retrieval"):
            session.history.clear()
    previous = session.timings.get(step, {})
    session.timings[step] = {
        "input_seconds": round(input_seconds, 1),
        "processing_seconds": round(processing_seconds, 3),
        "runs": previous.get("runs", 0) + 1,  # retrieval: one per question
        "total_input_seconds": round(previous.get("total_input_seconds", 0) + input_seconds, 1),
        "total_processing_seconds": round(
            previous.get("total_processing_seconds", 0) + processing_seconds, 3),
    }
    session.params[step] = {k: v for k, v in values.items() if k != "query"}
    session.results[step] = result
    session.summaries[step] = summary
    session.current = min(index + 1, len(STEP_NAMES) - 1)
    if step == "source" and "_loaded" in session.data:
        finish_loaded_index(session)
    # Remember which stages ran with recommended values rather than the user's input.
    (session.auto_steps.add if auto else session.auto_steps.discard)(step)
    if step == "retrieval":
        save_pipeline(session)
    if step == "source" and values.get("auto_run") and chain:
        return auto_run(session)
    return describe(session, ran=step) if respond else None

def auto_run(session):
    """
    Run every stage after the document up to Retrieval with its recommended values
    (submit fills missing fields with the recommendation), then ask for a question.
    Stops at a stage that fails, so the user can fix it there.
    """
    state = None
    while STEP_NAMES[session.current] != "retrieval":
        state = auto_step(session)
        if state.get("auto_stopped"):
            break
    return state or describe(session)

def auto_step(session):
    """
    Run the current stage (before Retrieval) with its recommended values, as auto-run does
    for each stage. The response says which stage ran; at Retrieval its message says
    auto-run is done, and after a failure `auto_stopped` is set.
    """
    step = STEP_NAMES[session.current]
    if step == "retrieval":
        raise FlowError("Auto-run is done: the flow is waiting for a question at Retrieval.")
    if step == "source":
        raise FlowError("Load the document first.")
    # The recommendation saves the index under a name from the source: note a replacement.
    existing = step == "vector_store" and (
        vector_store.VECTOR_STORE_DIR
        / f"{vector_store.safe_name(default_index_name(session))}.faiss").is_file()
    session.asked_at.pop(step, None)  # nobody typed anything: no input time
    try:
        submit(session, step, {}, respond=False, auto=True)
    except FlowError as exc:
        state = describe(session, ran=STEP_NAMES[session.current - 1], message=(
            f"Auto-run stopped at {STEP_TITLES[step]}: {exc} Check its values below and run it; "
            "the steps before it are done."))
        state["auto_stopped"] = True
        return state
    if existing and "saved" in (session.results.get("vector_store") or {}):
        session.data["_auto_replaced"] = True
    if STEP_NAMES[session.current] != "retrieval":
        return describe(session, ran=step)
    done = [STEP_TITLES[s] for s in STEP_NAMES if s in session.auto_steps]
    message = (f"Ran {', '.join(done)} with the recommended values. Ask your question below; "
               "use Edit on any step to change it.")
    saved = (session.results.get("vector_store") or {}).get("saved")
    if saved and session.data.pop("_auto_replaced", False) and "vector_store" in session.auto_steps:
        message += f" The saved index {Path(saved['index']).stem} was replaced with this one."
    return describe(session, ran=step, message=message)

def goto(session, step):
    """Go back to a finished stage to change it (nothing is cleared until it is re-run)."""
    if step not in STEP_NAMES:
        raise FlowError(f"Unknown step {step!r}.")
    index = STEP_NAMES.index(step)
    reachable = max([STEP_NAMES.index(s) for s in session.results] + [session.current])
    if index > reachable:
        raise FlowError(f"{STEP_TITLES[step]} is not reachable yet.")
    session.current = index
    # Editing again: the input clock for this stage restarts when its form is ready.
    session.asked_at.pop(step, None)
    return describe(session)

def apply_best(session):
    """
    Re-run chunking, embedding and the vector store with the best combination that
    Compare settings found; the flow then waits at Evals to confirm the new index.
    """
    best = session.data.get("best_settings")
    if not best:
        raise FlowError("Run Evals with compare_settings first.")
    store = session.params.get("vector_store") or {"index_type": "flat", "save": False}
    for step, params in [("chunking", best["chunking"]), ("embedding", best["embedding"]),
                         ("vector_store", store)]:
        submit(session, step, dict(params), respond=False)
    note = (f"Applied the best settings: {best['chunking']['method']} (size "
            f"{best['chunking']['size']}), {best['embedding']['embedding']}, and search mode "
            f"{best['search_mode']} is now recommended at Retrieval. Run Evals again to confirm.")
    if store.get("save"):
        note += f" The index was rebuilt and saved again as {store.get('name')}."
    return describe(session, ran="vector_store", message=note)

def index_name(session):
    """Name of the saved index this session's pipeline uses, or None if not on disk."""
    store = session.results.get("vector_store") or {}
    if store.get("loaded_from"):
        return store["loaded_from"]
    if store.get("saved"):
        return Path(store["saved"]["index"]).stem
    return None

def save_pipeline(session):
    """
    After a retrieval (all 7 stages done), write <index>.pipeline.json beside the
    saved index: every stage's settings, so the Ask page can reuse the pipeline.
    """
    name = index_name(session)
    if not name:
        return None
    settings = {step: {k: v for k, v in params.items() if k not in ("query", "questions", "auto_run")}
                for step, params in session.params.items()}
    path = vector_store.VECTOR_STORE_DIR / f"{name}.pipeline.json"
    path.write_text(json.dumps({
        "name": name,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "documents": [doc["name"] for doc in session.data["documents"]],
        "settings": settings,
    }, indent=2, ensure_ascii=False, default=str))
    return str(path)

def stage_values(session, step, given):
    """The given settings for a stage, completed with its recommended defaults."""
    fields = _apply_recommendation(ASK[step](session), recommend(session, step), {})
    return resolve_params(fields, given)
