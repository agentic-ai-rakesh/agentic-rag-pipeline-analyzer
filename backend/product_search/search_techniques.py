"""
Product search techniques, side by side (the Product page's POC). Every technique gets
the same products: those passing the price/category filters (a MongoDB query), so
only the ranking differs.

    keyword    exact word match: cosine of word counts (product_search.search). Finds
               only products that share the query's words.
    bm25       keyword ranking with BM25: rare words count more, repeated words less.
    semantic   meaning: sentence-transformers embeddings of every product in a FAISS
               index; "earphones" finds headphones, "sneakers" finds shoes.
    hybrid     BM25 + semantic fused by rank (reciprocal rank fusion, k=60): keeps exact
               names (brands, models) strong and also matches by meaning.
    llm        LLM search: hybrid picks 20 candidates, then an LLM reads the prompt and
               chooses the best, with a reason each, honouring constraints such as a
               price limit, brand or "in stock". The model comes from model_router
               (a chosen model, or auto model routing).

Each returns {technique, results: [{score, product, reason}], seconds, candidates,
score_label, note, llm}.
"""

import hashlib
import json
import os
import re
import threading
import time

import numpy as np

import model_router
from lang_smith import tracing
from rag_pipeline.utils import vector_store
from rag_pipeline.utils.embd import _load_sentence_transformer
from product_search.prompts.llm_search_prompt import LLM_SEARCH_PROMPT
from rag_pipeline.utils.search_modes import BM25

from product_search import store

TECHNIQUES = {
    "keyword": "🔤 Keyword (fixed)",
    "bm25": "📊 BM25",
    "semantic": "🧠 Semantic",
    "hybrid": "⚖️ Hybrid",
    "llm": "🤖 LLM search",
}
SCORE_LABELS = {"keyword": "word-match cosine", "bm25": "BM25 score", "semantic": "meaning cosine",
                "hybrid": "fused rank score (RRF)", "llm": "LLM's pick order"}
EMBEDDING_MODEL = os.getenv("PRODUCT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SEMANTIC_MIN = float(os.getenv("PRODUCT_SEMANTIC_MIN_SCORE", "0.2"))  # weaker matches are noise
RRF_K = 60
LLM_CANDIDATES = 20

_catalog, _lock = {}, threading.Lock()


# ---------------------------------------------------------------- the catalog index


def _catalog_index():
    """All products, their texts, a BM25 index and a FAISS index of their embeddings (cached)."""
    products = store.load_candidates({})
    texts = [store.product_to_text(p) for p in products]
    stamp = hashlib.sha256("\x1f".join(p["product_id"] + t for p, t in zip(products, texts)).encode()).hexdigest()
    with _lock:
        if _catalog.get("stamp") == stamp:
            return _catalog
        started = time.time()
        model = _load_sentence_transformer(EMBEDDING_MODEL)
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        index, _ = vector_store.build(vectors, "flat")
        _catalog.clear()
        _catalog.update(stamp=stamp, products=products, texts=texts, bm25=BM25(texts), index=index,
                        position={p["product_id"]: i for i, p in enumerate(products)},
                        model=model, build_seconds=round(time.time() - started, 2))
        return _catalog


def _candidate_ids(filters):
    return {p["product_id"] for p in store.load_candidates(store.build_filter(**filters))}


def _ranked(scores, catalog, allowed, k, floor=0.0):
    """[{score, product}] best first, only allowed products scoring above `floor`."""
    order = np.argsort(-scores)
    out = []
    for i in order:
        product = catalog["products"][i]
        if product["product_id"] in allowed and scores[i] > floor:
            out.append({"score": float(scores[i]), "product": product, "reason": ""})
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------- the techniques


def keyword(query, filters, k, min_score=store.MIN_SCORE, **_):
    report = {}
    results = store.search(query, k=k, min_score=min_score, report=report, **filters)
    return [{"score": s, "product": p, "reason": ""} for s, p in results], report["candidates"]


def bm25(query, filters, k, **_):
    catalog, allowed = _catalog_index(), _candidate_ids(filters)
    return _ranked(catalog["bm25"].scores(query), catalog, allowed, k), len(allowed)


def _semantic_scores(query, catalog):
    query_vector = catalog["model"].encode([query], normalize_embeddings=True, show_progress_bar=False)
    ids, scores = vector_store.search(catalog["index"], query_vector, len(catalog["products"]))
    full = np.zeros(len(catalog["products"]))
    full[ids] = scores
    return full


def semantic(query, filters, k, **_):
    catalog, allowed = _catalog_index(), _candidate_ids(filters)
    return _ranked(_semantic_scores(query, catalog), catalog, allowed, k, floor=SEMANTIC_MIN), len(allowed)


def hybrid(query, filters, k, **_):
    catalog, allowed = _catalog_index(), _candidate_ids(filters)
    fused = np.zeros(len(catalog["products"]))
    for scores in (catalog["bm25"].scores(query), _semantic_scores(query, catalog)):
        ranks = np.empty(len(scores), dtype=int)
        ranks[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
        fused += np.where(scores > 0, 1.0 / (RRF_K + ranks), 0.0)
    return _ranked(fused, catalog, allowed, k), len(allowed)


_MONEY = r"\$?\s*(\d+(?:\.\d+)?)"


def parse_constraints(query):
    """
    Self-query: hard constraints stated in the prompt, read by code (small models are
    unreliable with numbers). "under $40" -> max_price 40, "over 50" -> min_price 50,
    "between 20 and 40", "in stock" -> in_stock.
    """
    text = query.lower()
    found = {}
    between = re.search(r"between\s+" + _MONEY + r"\s*(?:and|-|to)\s*" + _MONEY, text)
    if between:
        found["min_price"], found["max_price"] = sorted(float(x) for x in between.groups())
    else:
        upper = re.search(r"(?:under|below|less than|cheaper than|up to|max(?:imum)?|within|<)\s*" + _MONEY, text)
        lower = re.search(r"(?:over|above|more than|at least|min(?:imum)?|>)\s*" + _MONEY, text)
        if upper:
            found["max_price"] = float(upper.group(1))
        if lower:
            found["min_price"] = float(lower.group(1))
    if re.search(r"\b(in stock|available|in-stock)\b", text):
        found["in_stock"] = True
    return found


def _merge(filters, constraints):
    """The sidebar's filters, narrowed by the prompt's constraints."""
    merged = dict(filters)
    if "max_price" in constraints:
        merged["max_price"] = min(x for x in (filters.get("max_price"), constraints["max_price"]) if x is not None)
    if "min_price" in constraints:
        merged["min_price"] = max(x for x in (filters.get("min_price"), constraints["min_price"]) if x is not None)
    return merged


def _product_line(p):
    stock = "out of stock" if p["stock"] == 0 else f"stock {p['stock']}"
    return (f"{p['product_id']} | {p['title']} | {p['brand']} | {p['category']} | ${p['price']:.2f} | "
            f"rating {p['rating']} | {stock} | " + "; ".join(p.get("bullets", [])[:4]))


def llm(query, filters, k, model=None, **_):
    """
    Self-query constraints, hybrid candidates, then the LLM picks and explains.
    Returns (results, candidates, llm info).
    """
    constraints = parse_constraints(query)
    candidates, allowed = hybrid(query, _merge(filters, constraints), LLM_CANDIDATES * 2)
    if constraints.get("in_stock"):
        candidates = [c for c in candidates if c["product"]["stock"] > 0]
    candidates = candidates[:LLM_CANDIDATES]
    if not candidates:
        return [], allowed, {"called": False, "constraints": constraints,
                             "note": "No product meets the filters and the constraints in the prompt."}
    payload = model_router.prompt_messages(
        LLM_SEARCH_PROMPT, question=query, k=k, products="\n".join(_product_line(c["product"]) for c in candidates))
    try:
        decision = model_router.route(query, model or model_router.AUTO, retrieved=len(candidates))
        text, usage, cost, seconds = model_router.call(decision["model"], payload, max_tokens=900,
                                                      temperature=0.0, json_mode=True)
    except model_router.LLMError as exc:  # shown on the page; the other techniques still work
        return [], allowed, {"called": True, "error": str(exc)[:300], "constraints": constraints,
                             "note": f"The LLM couldn't answer: {str(exc)[:200]}"}
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except ValueError:
        data = {}
    by_id = {c["product"]["product_id"]: c["product"] for c in candidates}
    # Only listed ids; the candidates already meet the constraints, so a pick can't break them.
    picks = [item for item in data.get("products", []) if isinstance(item, dict) and item.get("id") in by_id][:k]
    results = [{"score": float(len(picks) - i), "product": by_id[item["id"]],
                "reason": str(item.get("reason", ""))[:200]} for i, item in enumerate(picks)]
    costs = [c for c in (decision.get("cost"), cost) if c]
    info = {"called": True, "model": decision["model"], "name": decision["name"], "tier": decision["tier"],
            "mode": decision["mode"], "routed_by": decision.get("by"), "route_reason": decision.get("reason"),
            "understood": str(data.get("understood", ""))[:300], "note": str(data.get("note", ""))[:300],
            "tokens": usage, "cost": round(sum(costs), 6) if costs else None,
            "llm_seconds": round(seconds, 3), "route_seconds": decision.get("seconds"),
            "candidates_shown": len(candidates), "constraints": constraints}
    return results, allowed, info


RUN = {"keyword": keyword, "bm25": bm25, "semantic": semantic, "hybrid": hybrid, "llm": llm}


def run(technique, query, filters, k=5, min_score=store.MIN_SCORE, model=None):
    """One technique, timed and traced (LangSmith: product_search:<technique>)."""
    if technique not in RUN:
        raise ValueError(f"technique must be one of: {', '.join(RUN)}")
    started = time.time()
    with tracing.span(f"product_search:{technique}", inputs={"query": query, "filters": filters, "k": k},
                      tags=["product_search", technique]) as span:
        out = RUN[technique](query, filters, k, min_score=min_score, model=model)
        results, candidates = out[0], out[1]
        info = out[2] if len(out) > 2 else None
        seconds = round(time.time() - started, 3)
        span.end(outputs={"results": [r["product"]["product_id"] for r in results], "seconds": seconds})
    return {"technique": technique, "label": TECHNIQUES[technique], "score_label": SCORE_LABELS[technique],
            "results": results, "candidates": candidates, "seconds": seconds, "llm": info}
