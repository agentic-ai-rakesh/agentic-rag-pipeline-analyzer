"""
What the product agents know about the store: its categories and product types, and a
meaning vector per type (the average embedding of its products). The orchestrator uses
them to tell a product request from an off-topic one and to find the types a request
is about; the eval agent and the fallback agent use them too.

Measured on this catalog (all-MiniLM-L6-v2): real requests score 0.36 or more against
their closest type ("comfy sneakers for jogging" → Running Shoes 0.61), off-topic ones
0.24 or less ("car tyres" 0.24, "television" 0.16, "capital of France" 0.07).
"""

import re
import threading

import numpy as np

from product_search.agents.common import search_techniques

MATCH_MIN = 0.33      # below this the request matches nothing we sell
NEAR_BEST = 0.06      # types this close to the best one also count ("warm clothes" → 3 types)
RELEVANT_MIN = 0.30   # eval rules without types: a product this close to the request is relevant

_cache, _lock = {}, threading.Lock()


def index():
    """{types_by_category, types, centroids, products} for the current catalog (cached)."""
    catalog = search_techniques._catalog_index()
    with _lock:
        if _cache.get("stamp") == catalog["stamp"]:
            return _cache
        vectors = catalog["model"].encode(catalog["texts"], normalize_embeddings=True, show_progress_bar=False)
        by_category, members = {}, {}
        for i, p in enumerate(catalog["products"]):
            by_category.setdefault(p["category"], set()).add(p["item_type"])
            members.setdefault(p["item_type"], []).append(i)
        types = sorted(members)
        centroids = np.array([vectors[members[t]].mean(0) for t in types])
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        _cache.clear()
        _cache.update(stamp=catalog["stamp"], types=types, centroids=centroids, vectors=vectors,
                      by_category={c: sorted(t) for c, t in sorted(by_category.items())},
                      products=catalog["products"], model=catalog["model"])
        return _cache


def embed(text):
    return index()["model"].encode([text], normalize_embeddings=True, show_progress_bar=False)[0]


def match_types(query):
    """[(score, type)] best first, for every product type."""
    data = index()
    scores = data["centroids"] @ embed(query)
    return sorted(((float(s), t) for s, t in zip(scores, data["types"])), reverse=True)


def target_types(query):
    """The types a request is about (empty if it matches nothing we sell), and all scores."""
    scored = match_types(query)
    best = scored[0][0]
    if best < MATCH_MIN:
        return [], scored
    return [t for s, t in scored if s >= max(MATCH_MIN, best - NEAR_BEST)], scored


def similarity(query, products):
    """Meaning similarity of the request to each product (its text embedding)."""
    data = index()
    position = {p["product_id"]: i for i, p in enumerate(data["products"])}
    q = embed(query)
    return {p["product_id"]: float(data["vectors"][position[p["product_id"]]] @ q)
            for p in products if p["product_id"] in position}


def summary():
    """The store, in one line per category (for prompts and fallback replies)."""
    return "\n".join(f"- {c}: {', '.join(t)}" for c, t in index()["by_category"].items())


def _stem(word):
    """Singular-ish form, so "headphone" matches "Headphones" and "boots" matches "Boot"."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def brands():
    """{brand (lower case): its product types}, for the brands the store sells."""
    found = {}
    for p in index()["products"]:
        found.setdefault(p["brand"].lower(), set()).add(p["item_type"])
    return {b: sorted(t) for b, t in sorted(found.items())}


def brands_summary():
    """The store's brands in one line (for the orchestrator's prompt)."""
    return ", ".join(sorted({p["brand"] for p in index()["products"]}))


def named(query):
    """
    What the request names exactly: store brands, and product types whose full name is
    in it ("TechNova headphones" → brand technova, type Headphones; "laptop" names no
    type, since the store sells Laptop Bags, not laptops). Returns {brands, types}.
    """
    words = {_stem(w) for w in re.findall(r"[a-z0-9&']+", query.lower())}
    by_brand = brands()
    found_brands = sorted(b for b in by_brand if set(re.findall(r"[a-z0-9&']+", b)) <= words)
    found_types = sorted(t for t in index()["types"]
                         if {_stem(w) for w in re.findall(r"[a-z0-9&']+", t.lower())} <= words)
    return {"brands": found_brands, "types": found_types,
            "brand_types": sorted({t for b in found_brands for t in by_brand[b]})}
