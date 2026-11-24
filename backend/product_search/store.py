"""
Search the products stored in MongoDB (loaded by seed_products.py).

Filters (price range, category, brand) run as a MongoDB query; the matching
products are then ranked by cosine similarity between word-count vectors of
the query and of each product's text.

Usage:
    python product_search.py "wireless headphones"
    python product_search.py "yoga mat" --max-price 50
    python product_search.py "coffee maker" --max-price 20 --category "Home & Kitchen"
    python product_search.py "running shoes" --source json   # search products.json instead
    python product_search.py                                  # run the example searches
"""

import argparse
import json
import math
import re
from collections import Counter

from product_search.seed_products import JSON_PATH, get_collection

# Products scoring below this share no meaningful words with the query.
MIN_SCORE = 0.1
# A best match at or above this is a confident match; below it the UI warns.
CONFIDENCE_SCORE = 0.25

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "the", "to", "with", "made", "me", "i", "want", "need",
    "show", "find", "some", "any",
}


# ==========================================
# 1. EMBEDDING & SIMILARITY
# ==========================================
def tokenize(text):
    """Lowercase words and numbers; punctuation no longer sticks to words."""
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS]


def embed(text: str) -> Counter:
    """
    Word-count vector. In production, replace with a real embedding model
    (e.g. SentenceTransformers) and store the vectors in MongoDB.
    """
    return Counter(tokenize(text))


def cosine_similarity(vec1: Counter, vec2: Counter) -> float:
    """Cosine similarity between two sparse vectors (word -> count)."""
    numerator = sum(vec1[word] * vec2[word] for word in vec1.keys() & vec2.keys())
    denominator = math.sqrt(sum(v * v for v in vec1.values())) * math.sqrt(
        sum(v * v for v in vec2.values())
    )
    return numerator / denominator if denominator else 0.0


def product_to_text(p):
    # One document per product; price stays structured for filtering.
    lines = [p["title"], f"Brand: {p['brand']}", f"Category: {p['category']}"]
    lines += p.get("bullets", [])[:5]
    return "\n".join(lines)


# ==========================================
# 2. LOAD CANDIDATES (MongoDB filter, or products.json)
# ==========================================
def build_filter(min_price=None, max_price=None, category=None, brand=None):
    """MongoDB query for the structured filters."""
    query = {}
    if min_price is not None or max_price is not None:
        query["price"] = {}
        if min_price is not None:
            query["price"]["$gte"] = min_price
        if max_price is not None:
            query["price"]["$lte"] = max_price
    if category:
        query["category"] = {"$regex": f"^{re.escape(category)}$", "$options": "i"}
    if brand:
        query["brand"] = {"$regex": f"^{re.escape(brand)}$", "$options": "i"}
    return query


def matches(product, query):
    """Apply build_filter()'s query to a dict, for the products.json source."""
    price = query.get("price", {})
    if "$gte" in price and product["price"] < price["$gte"]:
        return False
    if "$lte" in price and product["price"] > price["$lte"]:
        return False
    for field in ("category", "brand"):
        if field in query and not re.match(query[field]["$regex"], product[field], re.I):
            return False
    return True


def load_candidates(query, source="mongo"):
    if source == "json":
        products = json.loads(JSON_PATH.read_text())
        return [p for p in products if matches(p, query)]
    return list(get_collection().find(query, {"_id": 0}))


def list_categories(source="mongo"):
    """[{"name": category, "count": products}] for every stored category, by name."""
    if source == "json":
        counts = Counter(p["category"] for p in json.loads(JSON_PATH.read_text()))
        return [{"name": name, "count": counts[name]} for name in sorted(counts)]
    pipeline = [
        {"$group": {"_id": "$category", "count": {"$sum": 1}}},
        {"$sort": {"_id": 1}},
    ]
    return [{"name": row["_id"], "count": row["count"]}
            for row in get_collection().aggregate(pipeline)]


# ==========================================
# 3. SEARCH
# ==========================================
def search(query, min_price=None, max_price=None, category=None, brand=None, k=5,
           source="mongo", min_score=MIN_SCORE, report=None):
    """
    Return up to k (score, product) pairs, best first, scoring at least min_score.
    `report`, if given, receives the number of products that passed the filters.
    """
    report = {} if report is None else report
    report["candidates"] = 0
    q_vec = embed(query)
    if not q_vec:
        return []
    candidates = load_candidates(build_filter(min_price, max_price, category, brand), source)
    report["candidates"] = len(candidates)
    scored = [(cosine_similarity(q_vec, embed(product_to_text(p))), p) for p in candidates]
    scored = [(score, p) for score, p in scored if score >= min_score]
    # Ties: higher rating first, then lower price.
    scored.sort(key=lambda pair: (-pair[0], -pair[1]["rating"], pair[1]["price"]))
    return scored[:k]


def print_results(results, empty_message="No matching products found."):
    if not results:
        print(empty_message)
    for score, p in results:
        print(f"[{score:.2f}] {p['product_id']} {p['title']} | {p['category']} | "
              f"${p['price']:.2f} | rating {p['rating']} | stock {p['stock']}")


def run_examples(source):
    print("=== TEST 1: 'Wireless Headphones' ===")
    print_results(search("Wireless Headphones", k=3, source=source))

    print("\n=== TEST 2: 'Yoga Mat' with max price $50 ===")
    print_results(search("Yoga Mat", max_price=50.0, k=3, source=source))

    print("\n=== TEST 3: 'Coffee Maker' with max price $20 ===")
    print_results(search("Coffee Maker", max_price=20.0, k=3, source=source),
                  "No coffee makers found under $20.")

    print("\n=== TEST 4: 'lightweight helmet' in Sports, $30-$150 ===")
    print_results(search("lightweight helmet", min_price=30, max_price=150, category="Sports",
                         k=3, source=source))


def main():
    parser = argparse.ArgumentParser(description="Search products in MongoDB.")
    parser.add_argument("query", nargs="?", help="What to search for")
    parser.add_argument("--min-price", type=float)
    parser.add_argument("--max-price", type=float)
    parser.add_argument("--category")
    parser.add_argument("--brand")
    parser.add_argument("-k", type=int, default=5, help="Number of results (default 5)")
    parser.add_argument("--source", choices=["mongo", "json"], default="mongo",
                        help="Search MongoDB (default) or products.json")
    args = parser.parse_args()

    try:
        if not args.query:
            run_examples(args.source)
            return
        print_results(search(args.query, args.min_price, args.max_price, args.category,
                             args.brand, args.k, args.source))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
