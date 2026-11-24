"""
Retrieval evals against a test set of real questions and expected answers, and a
comparison of pipeline settings on that test set. No LLM.

Test set: one case per line, "question | expected answer text". A chunk is
*relevant* to a case when it contains the expected text, or at least
MATCH_SHARE of its content words (stop words removed), so an answer worded a
little differently from the document still counts.

Metrics, over the top k results of each question (averaged over the cases):
    hit rate      share of questions with at least one relevant chunk in the top k
    precision@k   share of the top k chunks that are relevant
    recall@k      share of all relevant chunks that made the top k
    MRR           mean of 1 / rank of the first relevant chunk (0 if none)
    nDCG@k        rewards relevant chunks near the top; 1.0 = ideal order

Test sets can be saved to EVAL_SETS_DIR (default eval_sets/) and reused.
"""

import json
import math
import re
import time

from rag_pipeline import main_rag
from rag_pipeline.utils import search_modes
from rag_pipeline.utils.embd import make_embedder, tokenize

from utils.config import data_path

EVAL_SETS_DIR = data_path("EVAL_SETS_DIR", "eval_sets")  # rag/eval_sets/

MATCH_SHARE = 0.6
MAX_COMPARE_CONFIGS = 24


class EvalError(ValueError):
    """Bad test set or settings; the message is shown to the user."""


# ---------------------------------------------------------------- test sets


def parse_test_set(text):
    cases = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if "|" not in line:
            raise EvalError(f"Line {number} needs 'question | expected answer': {line.strip()!r}")
        question, expected = (part.strip() for part in line.split("|", 1))
        if not question or not expected:
            raise EvalError(f"Line {number} has an empty question or expected answer.")
        cases.append({"question": question, "expected": expected})
    return cases


def saved_test_sets():
    return sorted(path.stem for path in EVAL_SETS_DIR.glob("*.json")) if EVAL_SETS_DIR.is_dir() else []


def load_test_set(name):
    path = EVAL_SETS_DIR / f"{name}.json"
    if not path.is_file():
        raise EvalError(f"No saved test set named {name!r}.")
    return json.loads(path.read_text())["cases"]


def save_test_set(name, cases):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")[:60]
    if not safe:
        raise EvalError("Give the test set a name with letters or numbers.")
    EVAL_SETS_DIR.mkdir(parents=True, exist_ok=True)
    path = EVAL_SETS_DIR / f"{safe}.json"
    path.write_text(json.dumps({"name": safe, "cases": cases}, indent=2, ensure_ascii=False))
    return str(path)


# ---------------------------------------------------------------- relevance and metrics


def _normalize(text):
    return " ".join(text.casefold().split())


def is_relevant(chunk, expected):
    if _normalize(expected) in _normalize(chunk):
        return True
    wanted = set(tokenize(expected))
    if len(wanted) < 3:  # too few words to judge by overlap: require the exact text
        return False
    return len(wanted & set(tokenize(chunk))) / len(wanted) >= MATCH_SHARE


def score_case(ranked_ids, chunks, expected, k):
    relevant = {i for i, chunk in enumerate(chunks) if is_relevant(chunk, expected)}
    top = ranked_ids[:k]
    flags = [i in relevant for i in top]
    first = next((rank for rank, hit in enumerate(flags, 1) if hit), None)
    dcg = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(flags, 1) if hit)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return {
        "relevant_chunks": len(relevant),
        "first_relevant_rank": first,
        "hit": first is not None,
        "precision": sum(flags) / k,
        "recall": (sum(flags) / len(relevant)) if relevant else 0.0,
        "rr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def summarize(rows):
    count = len(rows) or 1
    return {
        "questions": len(rows),
        "hit_rate": round(sum(r["hit"] for r in rows) / count, 3),
        "precision_at_k": round(sum(r["precision"] for r in rows) / count, 3),
        "recall_at_k": round(sum(r["recall"] for r in rows) / count, 3),
        "mrr": round(sum(r["rr"] for r in rows) / count, 3),
        "ndcg_at_k": round(sum(r["ndcg"] for r in rows) / count, 3),
        "unanswerable": sum(r["relevant_chunks"] == 0 for r in rows),
    }


def evaluate(cases, chunks, embedder, vectors, bm25, k, search_mode="dense",
             vector_index=None, min_score=0.0):
    """Run every test question through the search and score the top k."""
    rows = []
    for case in cases:
        entries = search_modes.rank(case["question"], embedder.embed(case["question"]), vectors,
                                    bm25, mode=search_mode, min_score=min_score, n=max(k, 50),
                                    vector_index=vector_index)
        ranked = [e["index"] for e in entries]
        row = score_case(ranked, chunks, case["expected"], k)
        rows.append({**case, **row, "top_chunk": chunks[ranked[0]][:160] if ranked else ""})
    return summarize(rows), rows


# ---------------------------------------------------------------- comparing settings


def compare(documents, cases, chunk_configs, embed_configs, search_modes_to_try, k):
    """
    Score every (chunking, embedding, search mode) combination on the test set.
    documents: [{"name", "text"}]; chunk_configs: [{"method", "size", "overlap"[, "threshold"]}];
    embed_configs: [{"embedding", ...options}]. Returns rows sorted best first
    (nDCG@k, then MRR, then hit rate).
    """
    total = len(chunk_configs) * len(embed_configs) * len(search_modes_to_try)
    if total > MAX_COMPARE_CONFIGS:
        raise EvalError(f"{total} combinations; pick at most {MAX_COMPARE_CONFIGS} "
                        "(fewer methods, embeddings or search modes).")
    results = []
    for chunk_config in chunk_configs:
        extra = {"threshold": chunk_config["threshold"]} if chunk_config["method"] == "semantic_chunk" else {}
        chunks = []
        for doc in documents:
            chunks.extend(main_rag.CHUNKERS[chunk_config["method"]](
                doc["text"], size=chunk_config["size"], overlap=chunk_config.get("overlap", 0), **extra))
        if not chunks:
            continue
        bm25 = search_modes.BM25(chunks)
        for embed_config in embed_configs:
            options = {key: value for key, value in embed_config.items() if key != "embedding"}
            started = time.time()
            try:
                embedder = make_embedder(embed_config["embedding"], options).fit(chunks)
                vectors = embedder.embed_many(chunks)
            except (RuntimeError, OSError) as exc:
                raise EvalError(str(exc)) from exc
            build_seconds = time.time() - started
            for mode in search_modes_to_try:
                started = time.time()
                summary, _ = evaluate(cases, chunks, embedder, vectors, bm25, k, search_mode=mode)
                results.append({
                    "chunking": chunk_config, "embedding": embed_config, "search_mode": mode,
                    "chunks": len(chunks), **summary,
                    "seconds": round(build_seconds + time.time() - started, 2),
                })
    results.sort(key=lambda r: (r["ndcg_at_k"], r["mrr"], r["hit_rate"]), reverse=True)
    return results
