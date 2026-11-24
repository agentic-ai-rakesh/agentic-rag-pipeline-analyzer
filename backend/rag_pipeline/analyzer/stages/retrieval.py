"""
Stage 7, Retrieval: requery (spelling, abbreviations, expansion, split questions),
search, reranking, suggestions and step timings. Query/Prompt runs the same
run_retrieval() on saved pipelines.

    ask_retrieval(session)    the form
    run_retrieval(session, params)    the processing
"""

import difflib
import importlib.util
import math
import re
import time
from collections import Counter

import numpy as np

from rag_pipeline import main_rag
from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.forms import form_options
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.analyzer.session import PREVIEW_CHARS
from rag_pipeline.utils import guardrails
from rag_pipeline.utils import search_modes
from rag_pipeline.utils.embd import STOP_WORDS
from rag_pipeline.utils.embd import tokenize
from rag_pipeline.utils.retrieve import retrieve


RERANK_OPTIONS = {
    "none": "Keep the similarity order from the embedding search.",
    "lexical": "Rank by the share of question words found in the chunk.",
    "mmr": "Maximal marginal relevance: relevant but varied chunks, so near-duplicates "
           "don't fill the top K.",
    "cross_encoder": f"Neural reranker ({main_rag.CROSS_ENCODER_MODEL}) reads question and "
                     "chunk together; most precise, slower.",
}
REQUERY_OPTIONS = {
    "none": "Search with the question as typed.",
    "spell_fix": "Correct words that are not in the document to the closest word that is.",
    "expand_abbreviations": "Add the long form of abbreviations (genai → generative ai), "
                            "learned from the document or a built-in list.",
    "keyword_expansion": "Search once, add the most telling terms from the best chunks to "
                         "the question, and search again.",
    "multi_query": "Split a question with several parts (and, commas, ?) and search each "
                   "part; the results are merged.",
}


RETRIEVAL_PANEL = "Retrieval parameters"


def ask_retrieval(session):
    fields = [
        # highlight: drawn prominently; it stays outside the parameters panel.
        form_field("query", "Your question / Prompt", "text", "", required=True, highlight=True,
               placeholder="what is retrieval augmented generation?"),
        form_field("search_mode", "Search mode", "select", "dense",
               options=form_options(search_modes.SEARCH_MODES)),
        form_field("fusion", "Fusion (how the two rankings are combined)", "select", "rrf",
               options=form_options(search_modes.FUSIONS), show_if={"search_mode": ["hybrid"]}),
        form_field("rrf_k", "RRF k", "number", 60, min=1, max=500, integer=True,
               show_if={"search_mode": ["hybrid"], "fusion": ["rrf"]},
               help="Larger k evens out the weight of top and lower positions; 60 is standard."),
        form_field("alpha", "Dense weight (alpha)", "slider", 0.5, min=0.0, max=1.0, step=0.05,
               show_if={"search_mode": ["hybrid"], "fusion": ["weighted"]},
               help="1 = vectors only, 0 = BM25 only."),
        form_field("top_k", "Top K results", "number", main_rag.TOP_K, min=1, max=50, integer=True),
        form_field("min_score", "Min similarity score", "slider", main_rag.MIN_SCORE,
               min=0.0, max=1.0, step=0.01,
               help="Chunks below this are dropped. Neural embeddings score lower than TF-IDF."),
        form_field("requery", "Requery (rewrite the question before searching)", "select", "none",
               options=form_options(REQUERY_OPTIONS)),
        form_field("expansion_terms", "Terms to add", "number", 3, min=1, max=10, integer=True,
               show_if={"requery": ["keyword_expansion"]}),
        form_field("reranker", "Reranker", "select", main_rag.RERANKER,
               options=form_options(RERANK_OPTIONS)),
        form_field("mmr_lambda", "MMR balance (1 = relevance only, 0 = variety only)", "slider", 0.7,
               min=0.0, max=1.0, step=0.05, show_if={"reranker": ["mmr"]}),
        form_field("rerank_candidates", "Candidates passed to the reranker", "number",
               main_rag.RERANK_CANDIDATES, min=1, max=200, integer=True,
               show_if={"reranker": ["lexical", "mmr", "cross_encoder"]}),
    ]
    # panel: every other field goes in one collapsible group (UIs may collapse it).
    for item in fields[1:]:
        item["panel"] = RETRIEVAL_PANEL
    return fields


def keyword_index(session):
    """BM25 index over the current chunks, built once and reused."""
    if "bm25" not in session.data:
        session.data["bm25"] = search_modes.BM25(session.data["chunks"])
    return session.data["bm25"]


def vocabulary(session):
    """Words in the chunks (stop words removed) and how many chunks contain each."""
    if "vocabulary" not in session.data:
        df = Counter()
        for chunk in session.data["chunks"]:
            df.update(set(tokenize(chunk)))
        session.data["vocabulary"] = df
    return session.data["vocabulary"]


def spell_fix(session, query):
    """Replace words missing from the document with the closest word that is in it."""
    vocab = vocabulary(session)
    words = sorted(vocab)
    changes = []

    def fix(match):
        word = match.group(0)
        lower = word.lower()
        if len(lower) < 4 or lower in vocab or lower in STOP_WORDS or not lower.isalpha():
            return word
        close = difflib.get_close_matches(lower, words, n=1, cutoff=0.8)
        if close:
            changes.append({"from": word, "to": close[0]})
            return close[0]
        return word

    return re.sub(r"[A-Za-z]+", fix, query), changes


def expansion_terms(session, query, count):
    """Terms frequent in the best first-pass chunks but rare in the document overall."""
    vector = session.data["embedder"].embed(query)
    if not np.any(vector):
        return []
    top = np.argsort(session.data["vectors"] @ vector)[::-1][:3]
    vocab, total = vocabulary(session), len(session.data["chunks"])
    asked = set(tokenize(query))
    counts = Counter()
    for i in top:
        counts.update(word for word in tokenize(session.data["chunks"][i])
                      if word not in asked and len(word) > 2 and not word.isdigit())
    scored = {word: tf * math.log((1 + total) / (1 + vocab[word])) for word, tf in counts.items()}
    return [word for word, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:count]]


def expand_abbreviations(session, query):
    """'what is genai' -> 'what is genai (generative ai)'; returns (query, expansions)."""
    known = session.data.get("abbreviations") or {}
    expansions = []

    def expand(match):
        word = match.group(0)
        entry = known.get(word.lower())
        if not entry or entry[0] in query.lower():
            return word
        # A 2-letter one after a content word is part of a phrase ("generative ai"), not alone.
        before = re.findall(r"[A-Za-z]+", query[:match.start()])
        if len(word) <= 2 and before and before[-1].lower() not in STOP_WORDS | {"vs", "versus"}:
            return word
        expansions.append({"abbreviation": word, "long_form": entry[0], "source": entry[1]})
        return f"{word} ({entry[0]})"

    return re.sub(r"\b[A-Za-z][A-Za-z0-9]{1,9}\b", expand, query), expansions


def split_query(query):
    parts = re.split(r"\?|;|,|\band\b|\balso\b", query, flags=re.I)
    parts = [part.strip() for part in parts if part.strip()]
    return parts if len(parts) > 1 else [query]


def _requery(session, query, params):
    method = params["requery"]
    info = {"method": method, "queries": [query]}
    if method == "spell_fix":
        fixed, changes = spell_fix(session, query)
        info.update(queries=[fixed], changes=changes)
    elif method == "expand_abbreviations":
        expanded, expansions = expand_abbreviations(session, query)
        info.update(queries=[expanded], expansions=expansions)
    elif method == "keyword_expansion":
        terms = expansion_terms(session, query, params["expansion_terms"])
        info.update(queries=[" ".join([query] + terms)], added_terms=terms)
    elif method == "multi_query":
        info["queries"] = split_query(query)
    return info


def _requery_note(requery):
    """Why the text sent to the retriever is (or isn't) different from the question."""
    if not requery:
        return "Not sent: the guardrails blocked the question."
    method = requery["method"]
    if method == "none":
        return "Requery is off (none): the question is searched exactly as typed."
    if method == "spell_fix":
        changes = requery.get("changes") or []
        return ("Corrected " + ", ".join(f"{c['from']} → {c['to']}" for c in changes)) if changes \
            else "spell_fix found no misspelled words: every word is in the document."
    if method == "expand_abbreviations":
        expansions = requery.get("expansions") or []
        return ("Expanded " + ", ".join(f"{e['abbreviation']} → {e['long_form']} ({e['source']})"
                                        for e in expansions)) if expansions \
            else "No known abbreviations in the question."
    if method == "keyword_expansion":
        terms = requery.get("added_terms") or []
        return f"Added terms from the best chunks: {', '.join(terms)}" if terms else "No terms to add."
    queries = requery["queries"]
    return f"Split into {len(queries)} searches; results merged." if len(queries) > 1 \
        else "The question has one part, so it was not split."


def _redundancy(session, items):
    """Average cosine similarity between the returned chunks (1.0 = all the same)."""
    index = session.data.setdefault(
        "chunk_index", {chunk: i for i, chunk in enumerate(session.data["chunks"])})
    ids = [index[item["text"]] for item in items if item["text"] in index]
    if len(ids) < 2:
        return 0.0
    vectors = session.data["vectors"][ids]
    sims = vectors @ vectors.T
    n = len(ids)
    return float((sims.sum() - np.trace(sims)) / (n * (n - 1)))


def suggest(session, query, params, items, confidence):
    """Requery and rerank suggestions for the user, each with the reason."""
    queries, settings, notes = [], [], []
    vocab = vocabulary(session)
    asked = tokenize(query)
    known = [word for word in asked if word in vocab]

    # Suggestions start from the spelling-corrected question.
    fixed, changes = spell_fix(session, query)
    if changes and params["requery"] != "spell_fix":
        queries.append({"query": fixed, "why": "Fixes words not in the document: " + ", ".join(
            f"{c['from']} → {c['to']}" for c in changes)})
    base = fixed if changes else query
    expanded, expansions = expand_abbreviations(session, base)
    if expansions and params["requery"] != "expand_abbreviations":
        queries.insert(0, {"query": expanded, "why": "Adds the long form of " + ", ".join(
            f"{e['abbreviation']} = {e['long_form']}" for e in expansions)
            + "; the document mostly uses the long form."})
    if params["requery"] != "keyword_expansion":
        terms = expansion_terms(session, base, 3)
        if terms:
            queries.append({"query": f"{base} {' '.join(terms)}",
                            "why": f"Adds related terms from the best-matching chunks: {', '.join(terms)}."})
    unknown = [word for word in tokenize(base) if word not in vocab]
    still_known = [word for word in tokenize(base) if word in vocab]
    if unknown and still_known:
        queries.append({"query": " ".join(still_known),
                        "why": f"Drops words that never appear in the document: {', '.join(unknown)}."})
    if asked and not known and not changes:
        notes.append("None of the question's words appear in the document, so lowering the "
                     "min similarity won't help. Try other words, or check the document covers this.")
    if params["requery"] != "multi_query" and len(split_query(query)) > 1:
        settings.append({"label": "Search each part separately", "params": {"requery": "multi_query"},
                         "why": "The question has several parts; multi_query searches each one."})

    if not items and notes:
        pass
    elif not items:
        lower = round(max(0.0, params["min_score"] / 2), 2)
        settings.append({"label": f"Lower min similarity to {lower}", "params": {"min_score": lower},
                         "why": "No chunk reached the min similarity."})
    else:
        similarities = [item["tfidf_score"] for item in items]
        if len(items) < params["top_k"] and params["min_score"] > 0.05:
            lower = round(params["min_score"] / 2, 2)
            settings.append({"label": f"Lower min similarity to {lower}", "params": {"min_score": lower},
                             "why": f"Only {len(items)} of {params['top_k']} results reached the min similarity."})
        close = len(items) > 1 and max(similarities) - min(similarities) < 0.05
        if params["reranker"] != "cross_encoder" and (confidence == "low" or close) \
                and importlib.util.find_spec("sentence_transformers"):
            settings.append({"label": "Rerank with cross_encoder", "params": {"reranker": "cross_encoder"},
                             "why": "The scores are low or close together; a neural reranker reads "
                                    "the question and each chunk together to order them better."})
        redundancy = _redundancy(session, items)
        if params["reranker"] != "mmr" and redundancy > 0.5:
            settings.append({"label": "Rerank with mmr", "params": {"reranker": "mmr"},
                             "why": f"The results are very similar to each other (average "
                                    f"{redundancy:.2f}); MMR picks more varied chunks."})
        if params["reranker"] == "none" and len(items) > 1:
            settings.append({"label": "Rerank with lexical", "params": {"reranker": "lexical"},
                             "why": "No reranker is on; lexical puts chunks containing more of "
                                    "your words first."})
    return {"queries": queries[:3], "settings": settings[:3], "notes": notes}


def run_retrieval(session, params, record=True, keep_context=False):
    query = params["query"].strip()
    guard = session.data["guard"]
    # Seconds per step of this question, in the order they ran (only steps that ran).
    steps, clock = {}, time.perf_counter()
    searched, input_checks, blocked = guardrails.check_query(query, guard)
    if guard.enabled:
        steps["input_guardrails"] = time.perf_counter() - clock
    report = {"enabled": guard.enabled, "engine": guard.engine if guard.enabled else "",
              "blocked": blocked, "confidence": "", "searched_query": searched,
              "checks": input_checks}
    items, message, requery, suggestions = [], "", None, {"queries": [], "settings": [], "notes": []}
    search_scores, raw_texts = {}, {}
    if blocked:
        message = "Blocked by guardrails. " + "; ".join(
            f"{c['check']}: {c['detail']}" for c in input_checks if c["status"] == "block")
    else:
        clock = time.perf_counter()
        requery = _requery(session, searched, params)
        if requery["method"] != "none":
            steps["requery"] = time.perf_counter() - clock
        counts, merged, search_scores = {"low_quality_dropped": 0, "per_source_dropped": 0}, {}, {}
        on = guard.enabled
        try:
            for text in requery["queries"]:
                part = {}
                results = retrieve(
                    text,
                    session.data["embedder"],
                    session.data["vectors"],
                    session.data["chunks"],
                    session.data["sources"],
                    k=params["top_k"],
                    min_score=params["min_score"],
                    reranker=params["reranker"],
                    candidate_count=max(params.get("rerank_candidates", main_rag.RERANK_CANDIDATES),
                                        params["top_k"]),
                    cross_encoder_model=main_rag.CROSS_ENCODER_MODEL,
                    min_chunk_words=guard.min_chunk_words if on else 0,
                    min_alpha_ratio=guard.min_alpha_ratio if on else 0.0,
                    max_per_source=guard.max_per_source if on else 0,
                    report=part,
                    mmr_lambda=params.get("mmr_lambda", 0.7),
                    vector_index=session.data.get("index"),
                    search_mode=params.get("search_mode", "dense"),
                    keyword_index=keyword_index(session) if params.get("search_mode", "dense") != "dense" else None,
                    fusion=params.get("fusion", "rrf"),
                    rrf_k=params.get("rrf_k", 60),
                    alpha=params.get("alpha", 0.5),
                )
                for key in counts:
                    counts[key] += part.get(key, 0)
                for key, seconds in part.get("timings", {}).items():  # embed, search, rerank
                    steps[key] = steps.get(key, 0.0) + seconds
                search_scores.update(part.get("search_scores", {}))
                # multi_query: a chunk found by several parts keeps its best score.
                for result in results:
                    if result[3] not in merged or result[:2] > merged[result[3]][:2]:
                        merged[result[3]] = result
            ranked = sorted(merged.values(), key=lambda r: (r[0], r[1]), reverse=True)[:params["top_k"]]
            clock = time.perf_counter()
            items, output_checks, confidence = guardrails.check_results(ranked, guard, counts)
            if guard.enabled:
                steps["output_guardrails"] = time.perf_counter() - clock
            # Search scores are keyed by the original text (PII masking may change it).
            raw_texts = {rank: r[3] for rank, r in enumerate(ranked, 1)}
        except RuntimeError as exc:  # cross-encoder or guardrail engine missing
            raise FlowError(str(exc)) from exc
        report["checks"] = input_checks + output_checks
        report["confidence"] = confidence
        if not items:
            vocab = vocabulary(session)
            missing = [w for w in tokenize(query) if w not in vocab]
            message = f"Not covered by the document: no chunk scored above {params['min_score']:.2f}."
            if missing:
                message += (f" These words aren't in the document: {', '.join(missing)}. Try the "
                            "words the document uses, or turn on Understand query with LLM.")
        elif confidence == "low":
            top = max(item["tfidf_score"] for item in items)
            message = (f"Partial match: the best chunk scores {top:.2f}, below the confidence "
                       f"threshold {guard.confidence_score:.2f}. The chunks are related but may not "
                       "answer every part of your question; check them, or rephrase using words "
                       "from the document.")
        clock = time.perf_counter()
        suggestions = suggest(session, searched, params, items, confidence)
        steps["suggestions"] = time.perf_counter() - clock

    result = {
        "query": query,
        # How the question changed on its way to the retriever.
        "retriever_query": {
            "question": query,
            "after_guardrails": searched,
            "requery_method": requery["method"] if requery else None,
            "sent_to_retriever": requery["queries"] if requery else [],
            "changed": bool(requery) and requery["queries"] != [searched],
            "note": _requery_note(requery),
        },
        "requery": requery,
        "reranker": params["reranker"],
        "results": [
            {"rank": rank, "rerank_score": round(item["rerank_score"], 4),
             "similarity": round(item["tfidf_score"], 4), "source": item["source"],
             "text": item["text"][:PREVIEW_CHARS] + ("..." if len(item["text"]) > PREVIEW_CHARS else ""),
             "redactions": item["redactions"], "flags": item["flags"],
             # dense cosine, BM25 score and each one's rank; score = what the search mode used
             "search": search_scores.get(raw_texts.get(rank), {})}
            for rank, item in enumerate(items, 1)
        ],
        "search_mode": params.get("search_mode", "dense"),
        "guardrails": report,
        "suggestions": suggestions,
        "message": message,
        "step_timings": _step_timings(steps, params, session, guard, requery, blocked),
    }
    if keep_context:  # full chunk text (after PII masking) for the LLM; not sent to the UI
        result["_contexts"] = [{"rank": rank, "source": item["source"], "text": item["text"]}
                               for rank, item in enumerate(items, 1)]
    if record:
        session.history.insert(0, {"query": query, "results": len(items), "blocked": blocked,
                                   "confidence": report["confidence"]})
        del session.history[10:]
    status = "blocked" if blocked else f"{len(items)} results"
    return result, f"“{query[:40]}” · {status}"


RETRIEVAL_STEP_TITLES = {
    "input_guardrails": "Input guardrails",
    "requery": "Requery",
    "embed_query": "Embed question",
    "search": "Search",
    "rerank": "Rerank",
    "output_guardrails": "Output guardrails",
    "suggestions": "Suggestions",
}


def _step_timings(steps, params, session, guard, requery, blocked):
    """[{name, title, detail, seconds}] for the steps of one question that ran."""
    mode = params.get("search_mode", "dense")
    index = (session.results.get("vector_store") or {}).get("index_type")
    details = {
        "input_guardrails": f"{guard.engine}" + (" · blocked" if blocked else ""),
        "requery": requery["method"] if requery else "",
        "embed_query": (session.params.get("embedding") or {}).get("embedding", ""),
        "search": mode + (f" · FAISS {index}" if index and mode != "keyword" else "")
                  + (f" · {params.get('fusion')}" if mode == "hybrid" else ""),
        "rerank": params.get("reranker", ""),
        "output_guardrails": guard.engine,
        "suggestions": "",
    }
    return [{"name": name, "title": RETRIEVAL_STEP_TITLES[name], "detail": details[name],
             "seconds": round(seconds, 4)}
            for name, seconds in steps.items()]
