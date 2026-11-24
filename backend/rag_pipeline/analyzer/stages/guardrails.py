"""
Stage 6, Guardrails: the engine and the five checks on questions and results.

    ask_guardrails(session)    the form
    run_guardrails(session, params)    the processing
"""

import time


from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.utils import guardrails


def ask_guardrails(session):
    d = guardrails.GuardrailSettings()
    status = guardrails.engine_status()
    on = {"enabled": [True]}
    return [
        form_field("enabled", "Enable guardrails", "checkbox", d.enabled),
        form_field("engine", "Engine", "select", d.engine, show_if=on, options=[
            {"value": name, "label": name + ("" if status[name] == "ready" else " (unavailable)"),
             "help": f"{help_} Status: {status[name]}"}
            for name, help_ in guardrails.ENGINES.items()
        ]),
        form_field("check_length", "1. Limit question length", "checkbox", d.check_length, show_if=on),
        form_field("min_query_chars", "Min characters", "number", d.min_query_chars, min=0,
               max=10000, integer=True, show_if={**on, "check_length": [True]}),
        form_field("max_query_chars", "Max characters", "number", d.max_query_chars, min=1,
               max=10000, integer=True, show_if={**on, "check_length": [True]}),
        form_field("block_unsafe", "Block unsafe / prompt-injection questions", "checkbox",
               d.block_unsafe, show_if=on),
        form_field("blocked_terms", "Blocked terms (comma separated)", "text",
               ", ".join(d.blocked_terms), show_if=on, placeholder="salary, password"),
        form_field("redact_pii", "2. Redact PII", "checkbox", d.redact_pii, show_if=on),
        form_field("pii_entities", "PII types", "multiselect", d.pii_entities,
               options=[{"value": e, "label": e} for e in guardrails.PII_ENTITIES],
               show_if={**on, "redact_pii": [True]},
               help="PERSON and LOCATION need the presidio or nemo_guardrails engine."),
        form_field("check_confidence", "3. Warn on low confidence", "checkbox", d.check_confidence,
               show_if=on),
        form_field("confidence_score", "Confidence threshold (best similarity)", "slider",
               d.confidence_score, min=0.0, max=1.0, step=0.01,
               show_if={**on, "check_confidence": [True]}),
        form_field("max_per_source", "4. Max results per document (0 = no limit)", "number", 0,
               min=0, max=100, integer=True, show_if=on,
               help="Only matters when several documents are loaded."),
        form_field("min_chunk_words", "5. Skip chunks under N words", "number", d.min_chunk_words,
               min=0, max=1000, integer=True, show_if=on),
        form_field("min_alpha_ratio", "5. Skip chunks with fewer letters than", "slider",
               d.min_alpha_ratio, min=0.0, max=1.0, step=0.05, show_if=on),
    ]


def run_guardrails(session, params):
    settings = guardrails.GuardrailSettings()
    for name, value in params.items():
        setattr(settings, name, value)
    if isinstance(settings.blocked_terms, str):
        settings.blocked_terms = [t.strip() for t in settings.blocked_terms.split(",") if t.strip()]
    if not settings.enabled:
        session.data["guard"] = settings
        return {"enabled": False}, "off"

    status = guardrails.engine_status()[settings.engine]
    if status != "ready":
        raise FlowError(f"Engine {settings.engine} is not ready: {status}")
    # Warm up: loads the engine's models now, so the first question is not slow.
    started = time.time()
    try:
        guardrails.check_query("what does this document say?", settings)
    except RuntimeError as exc:
        raise FlowError(str(exc)) from exc
    session.data["guard"] = settings
    active = [label for flag, label in [
        (settings.check_length, f"question length {settings.min_query_chars}-{settings.max_query_chars}"),
        (settings.block_unsafe, "safety screen"),
        (bool(settings.blocked_terms), f"{len(settings.blocked_terms)} blocked terms"),
        (settings.redact_pii, f"PII redaction ({', '.join(settings.pii_entities)})"),
        (settings.check_confidence, f"confidence ≥ {settings.confidence_score:.2f}"),
        (settings.max_per_source > 0, f"max {settings.max_per_source} per document"),
        (settings.min_chunk_words > 0 or settings.min_alpha_ratio > 0, "chunk quality filter"),
    ] if flag]
    result = {"enabled": True, "engine": settings.engine, "engine_status": status,
              "active_checks": active, "warm_up_seconds": round(time.time() - started, 2)}
    return result, f"{settings.engine} · {len(active)} checks"
