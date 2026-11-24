"""
Stage 5, Evals: chunk statistics, self-retrieval, your test set, compare settings.

    ask_evals(session)    the form
    run_evals(session, params)    the processing
"""

import random
import statistics

import numpy as np

from rag_pipeline import main_rag
from rag_pipeline.analyzer import eval_metrics
from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.forms import form_options
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.utils import search_modes
from rag_pipeline.utils import vector_store
from rag_pipeline.utils.embd import DEFAULT_EMBEDDING_OPTIONS
from rag_pipeline.utils.embd import EMBEDDING_PARAMS
from rag_pipeline.analyzer.stages.chunking import CHUNKING_METHODS
from rag_pipeline.analyzer.stages.embedding import EMBEDDINGS
from rag_pipeline.analyzer.stages.retrieval import keyword_index


EVAL_CHECKS = {
    "chunk_stats": "Chunk statistics: sizes, very short chunks, duplicates.",
    "self_retrieval": "Self-retrieval: take a phrase from random chunks and check search "
                      "finds that chunk again (hit rate, MRR).",
    "test_set": "Your test set: questions with expected answers; scores this index with "
                "hit rate, precision@k, recall@k, MRR and nDCG@k.",
    "compare_settings": "Compare settings: tries the chunking methods, embeddings and search "
                        "modes you pick on your test set and ranks them.",
}


def ask_evals(session):
    saved = eval_metrics.saved_test_sets()
    uses_set = {"checks": ["test_set", "compare_settings"]}
    current_method = session.params.get("chunking", {}).get("method", main_rag.CHUNKING_METHOD)
    current_embedding = session.params.get("embedding", {}).get("embedding", main_rag.EMBEDDING)
    methods = list(dict.fromkeys([current_method, "recursive_chunk", "sentence_based_chunk"]))
    embeddings = list(dict.fromkeys([current_embedding, "tfidf"]))
    return [
        form_field("checks", "Evals to run (leave empty to skip)", "multiselect",
               ["chunk_stats", "self_retrieval"], options=form_options(EVAL_CHECKS)),
        form_field("sample_size", "Chunks to sample", "number", 20, min=1, max=500, step=5,
               integer=True, show_if={"checks": ["self_retrieval"]}),
        form_field("eval_k", "Score the top K results", "number", 3, min=1, max=50, step=1,
               integer=True, show_if={"checks": ["self_retrieval", "test_set", "compare_settings"]}),
        form_field("test_set_source", "Test set", "select", saved[-1] if saved else "new", show_if=uses_set,
               options=[{"value": "new", "label": "Type new questions"}]
               + [{"value": name, "label": f"Saved: {name}"} for name in saved]),
        form_field("questions", "Questions: one per line as  question | expected answer", "textarea", "",
               show_if={**uses_set, "test_set_source": ["new"]},
               placeholder="what is overfitting? | model learns noise in the training data\n"
                           "what does RAG stand for? | retrieval-augmented generation",
               help="A chunk counts as relevant when it contains the expected answer, or 60% "
                    "of its words."),
        form_field("save_as", "Save this test set as (optional)", "text", "",
               show_if={**uses_set, "test_set_source": ["new"]}, placeholder="ai_tutorial_questions"),
        form_field("eval_search_mode", "Search mode for the test set", "select", "hybrid",
               options=form_options(search_modes.SEARCH_MODES), show_if={"checks": ["test_set"]}),
        form_field("compare_chunking", "Chunking methods to compare", "multiselect", methods,
               options=[{"value": m, "label": m} for m in CHUNKING_METHODS],
               show_if={"checks": ["compare_settings"]},
               help="The current method keeps your size and overlap; others use their defaults."),
        form_field("compare_embeddings", "Embeddings to compare", "multiselect", embeddings,
               options=form_options(EMBEDDINGS), show_if={"checks": ["compare_settings"]},
               help="sentence_transformer takes a few seconds per chunking method."),
        form_field("compare_search_modes", "Search modes to compare", "multiselect", ["dense", "hybrid"],
               options=form_options(search_modes.SEARCH_MODES), show_if={"checks": ["compare_settings"]}),
    ]


def _normalize(text):
    return " ".join(text.casefold().split())


def _rank_containing(session, query, expected, k):
    """1-based rank of the first top-k chunk containing `expected`, else None."""
    vector = session.data["embedder"].embed(query)
    if not np.any(vector):
        return None, []
    if session.data.get("index") is not None:  # search the vector store, like retrieval does
        top, _ = vector_store.search(session.data["index"], vector, k)
    else:
        top = np.argsort(session.data["vectors"] @ vector)[::-1][:k]
    target = _normalize(expected)
    for rank, i in enumerate(top, 1):
        if target in _normalize(session.data["chunks"][i]):
            return rank, top
    return None, top


def _hit_metrics(rows):
    ranks = [row["rank"] for row in rows]
    return {
        "questions": len(rows),
        "hit_rate": round(sum(r is not None for r in ranks) / len(rows), 3) if rows else 0,
        "mrr": round(sum(1 / r for r in ranks if r) / len(rows), 3) if rows else 0,
    }


def run_evals(session, params):
    checks = params["checks"]
    if not checks:
        return {"skipped": True}, "skipped"
    chunks = session.data["chunks"]
    result, summary = {}, []

    if "chunk_stats" in checks:
        lengths = [len(chunk.split()) for chunk in chunks]
        normalized = [_normalize(chunk) for chunk in chunks]
        result["chunk_stats"] = {
            "chunks": len(chunks),
            "words_min": min(lengths),
            "words_median": statistics.median(lengths),
            "words_max": max(lengths),
            "under_20_words_pct": round(100 * sum(n < 20 for n in lengths) / len(lengths), 1),
            "duplicate_chunks": len(normalized) - len(set(normalized)),
        }
        summary.append(f"{result['chunk_stats']['under_20_words_pct']}% short")

    if "self_retrieval" in checks:
        candidates = [i for i, chunk in enumerate(chunks) if len(chunk.split()) >= 8]
        rng = random.Random(0)
        sample = rng.sample(candidates, min(params["sample_size"], len(candidates)))
        rows = []
        for i in sample:
            words = chunks[i].split()
            middle = len(words) // 2
            phrase = " ".join(words[max(0, middle - 6): middle + 6])
            rank, _ = _rank_containing(session, phrase, phrase, params["eval_k"])
            rows.append({"query": phrase, "chunk": i, "rank": rank})
        result["self_retrieval"] = {**_hit_metrics(rows), "k": params["eval_k"],
                                    "examples": rows[:5]}
        if not rows:
            result["self_retrieval"]["note"] = "No chunks with 8+ words to sample."
        summary.append(f"self-retrieval hit {result['self_retrieval']['hit_rate']:.0%}")

    if "test_set" in checks or "compare_settings" in checks:
        try:
            if params["test_set_source"] == "new":
                cases = eval_metrics.parse_test_set(params.get("questions", ""))
                if not cases:
                    raise FlowError("Type at least one 'question | expected answer' line, "
                                    "or pick a saved test set.")
                if params.get("save_as", "").strip():
                    result["test_set_saved"] = eval_metrics.save_test_set(params["save_as"].strip(), cases)
            else:
                cases = eval_metrics.load_test_set(params["test_set_source"])
        except eval_metrics.EvalError as exc:
            raise FlowError(str(exc)) from exc
        k = params["eval_k"]

    if "test_set" in checks:
        metrics, rows = eval_metrics.evaluate(
            cases, chunks, session.data["embedder"], session.data["vectors"], keyword_index(session),
            k, search_mode=params["eval_search_mode"], vector_index=session.data.get("index"))
        result["test_set"] = {**metrics, "k": k, "search_mode": params["eval_search_mode"], "rows": [
            {"question": r["question"], "expected": r["expected"], "rank": r["first_relevant_rank"],
             "relevant_chunks": r["relevant_chunks"], "precision": round(r["precision"], 2),
             "ndcg": round(r["ndcg"], 2), "top_chunk": r["top_chunk"]} for r in rows]}
        summary.append(f"test set nDCG {metrics['ndcg_at_k']:.2f}")

    if "compare_settings" in checks:
        current_chunking = session.params.get("chunking", {})
        current_embedding = session.params.get("embedding", {})
        env_sizes = {main_rag.CHUNKING_METHOD: (main_rag.CHUNK_SIZE, main_rag.CHUNK_OVERLAP)}
        chunk_configs = []
        for method in params["compare_chunking"]:
            if method == current_chunking.get("method"):
                chunk_configs.append(dict(current_chunking))
            else:
                size, overlap = env_sizes.get(method, CHUNKING_METHODS[method][1:3])
                config = {"method": method, "size": size, "overlap": overlap if method != "semantic_chunk" else 0}
                if method == "semantic_chunk":
                    config["threshold"] = main_rag.SEMANTIC_THRESHOLD
                chunk_configs.append(config)
        embed_configs = []
        for name in params["compare_embeddings"]:
            if name == current_embedding.get("embedding"):
                embed_configs.append(dict(current_embedding))
            else:
                options = {key: DEFAULT_EMBEDDING_OPTIONS[key] for key in EMBEDDING_PARAMS[name]}
                if "model_name" in options:
                    options["model_name"] = main_rag.EMBEDDING_MODEL
                embed_configs.append({"embedding": name, **options})
        if not (chunk_configs and embed_configs and params["compare_search_modes"]):
            raise FlowError("Pick at least one chunking method, embedding and search mode to compare.")
        try:
            rows = eval_metrics.compare(session.data["documents"], cases, chunk_configs, embed_configs,
                                     params["compare_search_modes"], k)
        except eval_metrics.EvalError as exc:
            raise FlowError(str(exc)) from exc
        for row in rows:
            row["is_current"] = (row["chunking"] == current_chunking
                                 and row["embedding"] == current_embedding)
        best = rows[0]
        session.data["best_settings"] = {"chunking": best["chunking"], "embedding": best["embedding"],
                                         "search_mode": best["search_mode"]}
        result["compare_settings"] = {"k": k, "questions": len(cases), "rows": rows,
                                      "best": session.data["best_settings"]}
        summary.append(f"best: {best['chunking']['method']} + {best['embedding']['embedding']} "
                       f"+ {best['search_mode']}")
    return result, " · ".join(summary)
