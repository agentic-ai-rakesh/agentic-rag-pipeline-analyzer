import time
from functools import lru_cache

import numpy as np

from rag_pipeline.utils.embd import tokenize
from rag_pipeline.utils.guardrails import is_low_quality


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name):
    """Load each configured cross-encoder once for interactive queries."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "Cross-encoder reranking requires sentence-transformers. "
            "Install it with: pip install -r requirements-cross-encoder.txt"
        ) from exc

    return CrossEncoder(model_name)


def _rerank_lexically(query, candidates):
    """Rank candidates by coverage of meaningful query terms, then TF-IDF score."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return [
            (float(tfidf_score), float(tfidf_score), source, text)
            for tfidf_score, source, text in candidates
        ]

    ranked = []
    for tfidf_score, source, text in candidates:
        chunk_terms = set(tokenize(text))
        coverage = len(query_terms & chunk_terms) / len(query_terms)
        ranked.append((coverage, float(tfidf_score), source, text))

    ranked.sort(key=lambda result: (result[0], result[1]), reverse=True)
    return [
        (coverage, tfidf_score, source, text)
        for coverage, tfidf_score, source, text in ranked
    ]


def _rerank_with_cross_encoder(query, candidates, model_name):
    """Score query/chunk pairs with a locally run sentence-transformers model."""
    model = _load_cross_encoder(model_name)
    pairs = [(query, text) for _, _, text in candidates]
    rerank_scores = np.asarray(model.predict(pairs)).reshape(-1)
    ranked = [
        (float(rerank_score), float(tfidf_score), source, text)
        for rerank_score, (tfidf_score, source, text) in zip(
            rerank_scores, candidates
        )
    ]
    ranked.sort(key=lambda result: result[0], reverse=True)
    return ranked


def _rerank_with_mmr(query_vector, candidates, candidate_vectors, mmr_lambda):
    """
    Maximal marginal relevance: repeatedly pick the candidate most similar to the
    query and least similar to the chunks already picked, so near-duplicates
    don't fill the top K. mmr_lambda 1.0 = relevance only, 0.0 = variety only.
    """
    relevance = candidate_vectors @ query_vector
    remaining, ranked = list(range(len(candidates))), []
    picked_vectors = []
    while remaining:
        def mmr_score(j):
            redundancy = max((float(candidate_vectors[j] @ v) for v in picked_vectors), default=0.0)
            return mmr_lambda * float(relevance[j]) - (1 - mmr_lambda) * redundancy
        best = max(remaining, key=mmr_score)
        score = mmr_score(best)
        remaining.remove(best)
        picked_vectors.append(candidate_vectors[best])
        similarity, source, text = candidates[best]
        ranked.append((score, float(similarity), source, text))
    return ranked


RERANKERS = ["none", "lexical", "mmr", "cross_encoder"]


def retrieve(
    query,
    embedder,
    chunk_vectors,
    chunks,
    sources,
    k,
    min_score,
    reranker,
    candidate_count,
    cross_encoder_model,
    min_chunk_words=0,
    min_alpha_ratio=0.0,
    max_per_source=0,
    report=None,
    mmr_lambda=0.7,
    vector_index=None,
    search_mode="dense",
    keyword_index=None,
    fusion="rrf",
    rrf_k=60,
    alpha=0.5,
):
    print("Loading retrieve .....")
    # Guardrail counts for the API's report (chunk quality and per-source limit).
    report = {} if report is None else report
    report.update(low_quality_dropped=0, per_source_dropped=0)
    # Seconds spent in each part, for the step-wise timing on the UI.
    timings = report["timings"] = {}
    clock = time.perf_counter()
    # Encode the query with the same vocabulary and weights used for document chunks.
    query_vector = embedder.embed(query)
    timings["embed_query"] = time.perf_counter() - clock
    # An all-zero vector means none of the query's words were in the indexed vocabulary;
    # only a keyword search can still find something.
    if not np.any(query_vector) and search_mode == "dense":
        return []

    from rag_pipeline.utils import search_modes

    clock = time.perf_counter()
    if keyword_index is None and search_mode != "dense":
        keyword_index = search_modes.BM25(chunks)
    # Dense (FAISS or full scan), BM25 keyword, or both fused; best first. Extra
    # entries cover duplicates and chunks the quality filter drops.
    entries = search_modes.rank(
        query, query_vector, chunk_vectors, keyword_index, mode=search_mode,
        min_score=min_score, n=max(candidate_count * 5, 50), vector_index=vector_index,
        fusion=fusion, rrf_k=rrf_k, alpha=alpha)
    report["search_scores"] = {}
    candidates, candidate_ids, primary = [], [], []
    # Store normalized text so case or repeated whitespace does not make a duplicate.
    seen_chunks = set()

    for entry in entries:
        i = entry["index"]
        normalized_chunk = " ".join(chunks[i].casefold().split())
        # Skip text already returned from another chunk or source document.
        if normalized_chunk in seen_chunks:
            continue

        # Keep the original text and source for display, not the normalized comparison key.
        seen_chunks.add(normalized_chunk)
        # Guardrail: skip page footers, lone headings and symbol-heavy chunks.
        if is_low_quality(chunks[i], min_chunk_words, min_alpha_ratio):
            report["low_quality_dropped"] += 1
            continue
        # The cosine similarity stays the candidate's score (confidence checks use it);
        # the search mode's own score sets the order.
        candidates.append((entry["dense"], sources[i], chunks[i]))
        candidate_ids.append(i)
        primary.append(entry["score"])
        report["search_scores"][chunks[i]] = {k: entry[k] for k in
                                              ("score", "dense", "bm25", "dense_rank", "bm25_rank")}
        # Retrieve a larger candidate set first so reranking has alternatives to compare.
        if len(candidates) == candidate_count:
            break

    timings["search"] = time.perf_counter() - clock
    # Nothing passed MIN_SCORE; the cross-encoder cannot score an empty list.
    if not candidates:
        return []

    clock = time.perf_counter()

    if reranker == "none":
        # Keep the search order (similarity, BM25 or fused score).
        ranked = [(float(score), float(similarity), source, text)
                  for score, (similarity, source, text) in zip(primary, candidates)]
    elif reranker == "lexical":
        ranked = _rerank_lexically(query, candidates)
    elif reranker == "mmr":
        ranked = _rerank_with_mmr(query_vector, candidates, chunk_vectors[candidate_ids], mmr_lambda)
    elif reranker == "cross_encoder":
        ranked = _rerank_with_cross_encoder(query, candidates, cross_encoder_model)
    else:
        raise ValueError(f"Unsupported reranker: {reranker!r}")
    if reranker != "none":
        timings["rerank"] = time.perf_counter() - clock

    if not max_per_source:
        # Each item is (reranker score, TF-IDF score, source filename, original chunk text).
        return ranked[:k]

    # Guardrail: keep at most max_per_source results per PDF, in rank order.
    kept, per_source = [], {}
    for result in ranked:
        source = result[2]
        if per_source.get(source, 0) >= max_per_source:
            report["per_source_dropped"] += 1
            continue
        per_source[source] = per_source.get(source, 0) + 1
        kept.append(result)
        if len(kept) == k:
            break
    return kept
