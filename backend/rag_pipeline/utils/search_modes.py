"""
Search modes for retrieval: dense (vectors), keyword (BM25) and hybrid (both).

    dense    cosine similarity of embedding vectors (through FAISS when indexed);
             chunks below min_score are dropped
    keyword  BM25 over the chunks' words: rewards rare words that occur in the
             chunk, normalized for chunk length; chunks sharing no word are dropped
    hybrid   both rankings fused into one:
               rrf       Reciprocal Rank Fusion: sum of 1 / (rrf_k + rank) over both
                         lists; uses only positions, so the scales don't matter
               weighted  alpha * dense + (1 - alpha) * BM25, each scaled to 0-1
             a chunk qualifies through either side (dense >= min_score, or BM25 > 0)

rank() returns entries sorted best first:
    {"index", "score" (what the ranking used), "dense", "bm25", "dense_rank", "bm25_rank"}
"""

import math
from collections import Counter

import numpy as np

from rag_pipeline.utils.embd import tokenize

SEARCH_MODES = {
    "dense": "Embedding similarity: matches meaning (neural) or weighted words (TF-IDF).",
    "keyword": "BM25 keyword search: exact words, rare words count more. Good for names, "
               "codes and abbreviations.",
    "hybrid": "Both: the vector search and BM25 rankings are fused, so a chunk found by "
              "either can rank high. Usually the best overall.",
}
FUSIONS = {
    "rrf": "Reciprocal Rank Fusion: combines positions in the two rankings (robust, no tuning).",
    "weighted": "Weighted sum of both scores scaled to 0-1; alpha sets the dense share.",
}


class BM25:
    """Okapi BM25 over tokenized chunks (stop words removed, as in embd.tokenize)."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        docs = [tokenize(chunk) for chunk in chunks]
        self.lengths = np.array([len(doc) for doc in docs], dtype=float)
        self.avg_length = float(self.lengths.mean()) if len(docs) else 0.0
        self.counts = [Counter(doc) for doc in docs]
        df = Counter(word for doc in docs for word in set(doc))
        n = len(docs)
        self.idf = {word: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for word, freq in df.items()}

    def scores(self, query):
        """BM25 score of every chunk for the query (0 = shares no word)."""
        result = np.zeros(len(self.counts))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avg_length, 1e-9))
        for word in set(tokenize(query)):
            idf = self.idf.get(word)
            if idf is None:
                continue
            tf = np.array([counts.get(word, 0) for counts in self.counts], dtype=float)
            result += idf * tf * (self.k1 + 1) / (tf + norm)
        return result


def _dense_scores(query_vector, vectors, vector_index, n):
    """{chunk index: cosine} for the n nearest chunks (FAISS) or for all of them."""
    if vector_index is not None:
        from rag_pipeline.utils import vector_store

        ids, found = vector_store.search(vector_index, query_vector, n)
        return dict(zip(ids.tolist(), found.tolist()))
    sims = vectors @ query_vector
    return {i: float(s) for i, s in enumerate(sims)}


def rank(query, query_vector, vectors, bm25, mode="dense", min_score=0.0, n=50,
         vector_index=None, fusion="rrf", rrf_k=60, alpha=0.5):
    """Rank chunks for a query; see the module docstring for the modes."""
    count = len(vectors)
    n = min(count, max(n, 1))
    dense = _dense_scores(query_vector, vectors, vector_index, n) if np.any(query_vector) else {}
    keyword = bm25.scores(query) if mode in ("keyword", "hybrid") else np.zeros(count)

    dense_hits = sorted((i for i, s in dense.items() if s >= min_score), key=lambda i: -dense[i])[:n]
    keyword_hits = [int(i) for i in np.argsort(-keyword)[:n] if keyword[i] > 0]
    dense_rank = {i: r for r, i in enumerate(dense_hits, 1)}
    bm25_rank = {i: r for r, i in enumerate(keyword_hits, 1)}

    def cosine(i):
        if i in dense:
            return dense[i]
        return float(vectors[i] @ query_vector) if np.any(query_vector) else 0.0

    if mode == "dense":
        chosen = {i: dense[i] for i in dense_hits}
    elif mode == "keyword":
        top = keyword[keyword_hits[0]] if keyword_hits else 1.0
        chosen = {i: float(keyword[i] / top) for i in keyword_hits}  # best = 1.0
    elif fusion == "rrf":
        chosen = {}
        for i in set(dense_hits) | set(keyword_hits):
            chosen[i] = sum(1 / (rrf_k + ranks[i]) for ranks in (dense_rank, bm25_rank) if i in ranks)
    else:  # weighted
        pool = set(dense_hits) | set(keyword_hits)
        dense_values = {i: cosine(i) for i in pool}
        low, high = (min(dense_values.values()), max(dense_values.values())) if pool else (0, 1)
        top = max((keyword[i] for i in pool), default=0) or 1.0
        chosen = {i: alpha * ((dense_values[i] - low) / ((high - low) or 1))
                  + (1 - alpha) * float(keyword[i] / top) for i in pool}

    entries = [{"index": i, "score": float(score), "dense": round(cosine(i), 4),
                "bm25": round(float(keyword[i]), 3), "dense_rank": dense_rank.get(i),
                "bm25_rank": bm25_rank.get(i)}
               for i, score in chosen.items()]
    entries.sort(key=lambda e: (-e["score"], -e["dense"]))
    return entries
