"""
The RAG pipeline's LLM tasks (prompts in chat/prompts/, the model from model_router):

    answer          write the answer from the retrieved chunks (answer_prompt.py, or the
                    agent's own: docs_rag_prompt.py / urls_rag_prompt.py); in auto mode a
                    failing model hands over to the next of its tier
    rewrite_query   "Understand query with LLM": a lite model turns the question into
                    search words (query_rewrite_prompt.py)
"""

import os

from model_router import FALLBACK_ORDER, LLMError, call, get_model, list_models, parse_json, prompt_messages
from rag_pipeline.chat.prompts.answer_prompt import ANSWER_PROMPT
from rag_pipeline.chat.prompts.query_rewrite_prompt import QUERY_REWRITE_PROMPT

def answer(query, contexts, decision, protected=(), partial=False, prompt=None):
    """
    Write the answer from `contexts` ([{"rank", "source", "text"}]) with the routed
    model. In auto mode a failing model hands over to the next usable one of
    the same tier. Returns {text, model, name, usage, cost, seconds, fallback_from}.
    """
    # Sources go to the LLM as "Document 1, 2, ..." when anything was masked: a file name or
    # URL could reveal the masked details (e.g. a name in "Jane_Doe_CV.pdf").
    aliases = {}
    for c in contexts:
        aliases.setdefault(c["source"], f"Document {len(aliases) + 1}")
    label = (lambda src: aliases[src]) if protected else (lambda src: src)
    context = "\n\n".join(f"[{c['rank']}] (source: {label(c['source'])})\n{c['text']}" for c in contexts)
    notes = []
    if protected:
        notes.append("Masked for privacy in this context: " + ", ".join(protected) + ".")
    if partial:
        notes.append("Retrieval confidence is low: the context may cover only part of the question.")
    note = ("\n\nNotes: " + " ".join(notes)) if notes else ""
    # An agent can bring its own prompt (prompts/docs_rag_prompt.py, urls_rag_prompt.py).
    messages = prompt_messages(prompt or ANSWER_PROMPT, context=context, notes=note, question=query)
    tries = [decision["model"]]
    if decision["mode"] == "auto":
        usable = {m["id"] for m in list_models() if m["available"]}
        tries += [m for m in FALLBACK_ORDER[decision["tier"]] if m in usable and m != decision["model"]]
    errors = []
    for model_id in tries:
        try:
            text, usage, cost, seconds = call(model_id, messages)
        except LLMError as exc:
            errors.append(str(exc))
            continue
        return {"text": text, "model": model_id, "name": get_model(model_id)["name"],
                "usage": usage, "cost": cost, "seconds": round(seconds, 4),
                "fallback_from": decision["model"] if errors else None, "errors": errors}
    raise LLMError(" | ".join(errors))


REWRITE_MODEL = os.getenv("QUERY_REWRITE_MODEL", "gemini-lite")


def rewrite_query(query, missing_words=(), model_id=None):
    """
    A lite model rewrites the question into search words. Returns {query, changes,
    model, name, seconds, usage, cost}; raises LLMError if it fails.
    """
    model_id = model_id or REWRITE_MODEL
    hint = (f"\nWords in the question that the documents don't contain: {', '.join(missing_words)}"
            if missing_words else "")
    text, usage, cost, seconds = call(model_id, prompt_messages(QUERY_REWRITE_PROMPT, question=query, hint=hint),
                                      max_tokens=150, temperature=0.0, json_mode=True)
    data = parse_json(text)
    rewritten = " ".join(str(data.get("query", "")).split())[:500]
    if not rewritten:
        raise LLMError(f"{get_model(model_id)['name']} returned no rewritten query.")
    return {"query": rewritten, "changes": str(data.get("changes", ""))[:300],
            "model": model_id, "name": get_model(model_id)["name"],
            "seconds": round(seconds, 4), "usage": usage, "cost": cost}
