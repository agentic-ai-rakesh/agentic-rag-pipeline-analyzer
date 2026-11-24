"""
Stage 3, Embeddings: the five embedding options.

    ask_embedding(session)    the form
    run_embedding(session, params)    the processing
"""

import time

import numpy as np

from rag_pipeline import main_rag
from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.forms import form_options
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.utils.embd import DEFAULT_EMBEDDING_OPTIONS
from rag_pipeline.utils.embd import EMBEDDING_PARAMS
from rag_pipeline.utils.embd import SENTENCE_TRANSFORMER_MODELS
from rag_pipeline.utils.embd import make_embedder


EMBEDDINGS = {
    "tfidf": "Word counts weighted by rarity (IDF). Fast; matches exact words.",
    "bag_of_words": "Plain word counts, no rarity weighting. Simplest baseline.",
    "char_ngram_tfidf": "TF-IDF over character pieces; tolerates typos and word forms.",
    "lsa": "TF-IDF compressed into topics with SVD, so related words can match.",
    "sentence_transformer": "Pretrained neural model; matches meaning, not just words.",
}


def ask_embedding(session):
    uses = {param: [name for name, params in EMBEDDING_PARAMS.items() if param in params]
            for param in DEFAULT_EMBEDDING_OPTIONS}
    defaults = {**DEFAULT_EMBEDDING_OPTIONS, "model_name": main_rag.EMBEDDING_MODEL}
    return [
        form_field("embedding", "Embedding model", "select", main_rag.EMBEDDING,
               options=form_options(EMBEDDINGS)),
        form_field("model_name", "Pretrained model", "select", defaults["model_name"],
               options=[{"value": m, "label": m} for m in SENTENCE_TRANSFORMER_MODELS],
               show_if={"embedding": uses["model_name"]},
               help="Downloaded the first time it is used."),
        form_field("dimensions", "Topics (dimensions)", "number", defaults["dimensions"],
               min=2, max=500, step=10, integer=True, show_if={"embedding": uses["dimensions"]},
               help="Capped at the number of chunks."),
        form_field("char_n", "Character n-gram length", "slider", defaults["char_n"],
               min=2, max=6, step=1, integer=True, show_if={"embedding": uses["char_n"]}),
        form_field("ngram_max", "Word n-grams", "select", defaults["ngram_max"], options=[
            {"value": 1, "label": "1 (words)"}, {"value": 2, "label": "1-2 (+ word pairs)"},
            {"value": 3, "label": "1-3 (+ triples)"}], show_if={"embedding": uses["ngram_max"]}),
        form_field("stop_words", "Remove stop words", "checkbox", defaults["stop_words"],
               show_if={"embedding": uses["stop_words"]}),
        form_field("sublinear_tf", "Sublinear TF (1 + log count)", "checkbox",
               defaults["sublinear_tf"], show_if={"embedding": uses["sublinear_tf"]}),
    ]


def run_embedding(session, params):
    name = params.pop("embedding")
    if "ngram_max" in params:
        params["ngram_max"] = int(params["ngram_max"])
    chunks = session.data["chunks"]
    started = time.time()
    try:
        embedder = make_embedder(name, params).fit(chunks)
        vectors = embedder.embed_many(chunks)
    except (RuntimeError, OSError) as exc:  # sentence-transformers missing / download failed
        raise FlowError(str(exc)) from exc
    seconds = round(time.time() - started, 2)
    session.data.update(embedder=embedder, vectors=vectors)

    nonzero = float(np.mean(np.count_nonzero(vectors, axis=1)))
    result = {
        "embedding": name,
        "options": params,
        "vector_size": embedder.dim,
        "chunks_embedded": len(chunks),
        "avg_nonzero_values": round(nonzero, 1),
        "seconds": seconds,
    }
    return result, f"{name} · vector size {embedder.dim} · {seconds}s"
