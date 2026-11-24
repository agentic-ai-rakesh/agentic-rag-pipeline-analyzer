"""
RAG Pipeline Analyzer, terminal version: load -> chunk -> embed -> retrieve.

- Loading:   PDFs are read with `pdftotext`.
- Chunking:  fixed-size words, sentences, paragraphs, recursive or semantic.
- Embedding: TF-IDF (default), bag-of-words, character n-grams, LSA, or a
             sentence-transformers model.
- Retrieval: cosine similarity between the query vector and every chunk vector.
- Reranking: lexical overlap or an optional sentence-transformers cross-encoder.

Usage:
    python3 main_rag.py                      # interactive: type questions, 'exit' to quit
    python3 main_rag.py "what is RAG?"       # one-off question

Pipeline settings are loaded from the .env file beside this script.
"""

import os
import sys
from pathlib import Path


from rag_pipeline.utils.chunks import (
    fixed_size_chunk,
    load_pdf,
    paragraph_chunk,
    recursive_chunk,
    semantic_chunk,
    sentence_based_chunk,
)
from rag_pipeline.utils.embd import (
    DEFAULT_EMBEDDING_OPTIONS,
    EMBEDDING_PARAMS,
    SENTENCE_TRANSFORMER_MODELS,
    make_embedder,
)
from rag_pipeline.utils.retrieve import retrieve

from utils.config import ROOT  # noqa: E402  (loads the repo's .env)

BASE_DIR = ROOT


def _int_setting(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc


def _float_setting(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc


PDF_FOLDER = Path(os.getenv("PDF_FOLDER", ".")).expanduser()
if not PDF_FOLDER.is_absolute():
    PDF_FOLDER = BASE_DIR / PDF_FOLDER
PDF_FOLDER = PDF_FOLDER.resolve()

CHUNK_SIZE = _int_setting("CHUNK_SIZE", 120)
CHUNK_OVERLAP = _int_setting("CHUNK_OVERLAP", 30)
CHUNKING_METHOD = os.getenv("CHUNKING_METHOD", "fixed_size_chunk").strip()
SEMANTIC_THRESHOLD = _float_setting("SEMANTIC_THRESHOLD", 0.1)
EMBEDDING = os.getenv("EMBEDDING", "tfidf").strip()
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", DEFAULT_EMBEDDING_OPTIONS["model_name"]
).strip()
TOP_K = _int_setting("TOP_K", 3)
MAX_PREVIEW_CHARS = _int_setting("MAX_PREVIEW_CHARS", 500)
MIN_SCORE = _float_setting("MIN_SCORE", 0.15)
RERANKER = os.getenv("RERANKER", "lexical").strip()
RERANK_CANDIDATES = _int_setting("RERANK_CANDIDATES", 20)
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
).strip()
PDFTOTEXT_BIN = os.getenv("PDFTOTEXT_BIN", "pdftotext").strip()

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than zero.")
if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be at least zero and less than CHUNK_SIZE.")
CHUNKERS = {
    "fixed_size_chunk": fixed_size_chunk,
    "sentence_based_chunk": sentence_based_chunk,
    "paragraph_chunk": paragraph_chunk,
    "recursive_chunk": recursive_chunk,
    "semantic_chunk": semantic_chunk,
}
if CHUNKING_METHOD not in CHUNKERS:
    allowed_methods = ", ".join(CHUNKERS)
    raise ValueError(
        f"CHUNKING_METHOD must be one of: {allowed_methods}. "
        f"Received: {CHUNKING_METHOD!r}"
    )
if not 0.0 <= SEMANTIC_THRESHOLD <= 1.0:
    raise ValueError("SEMANTIC_THRESHOLD must be between 0 and 1.")
if EMBEDDING not in EMBEDDING_PARAMS:
    raise ValueError(
        f"EMBEDDING must be one of: {', '.join(EMBEDDING_PARAMS)}. Received: {EMBEDDING!r}"
    )
if EMBEDDING_MODEL not in SENTENCE_TRANSFORMER_MODELS:
    raise ValueError(
        f"EMBEDDING_MODEL must be one of: {', '.join(SENTENCE_TRANSFORMER_MODELS)}."
    )
if TOP_K <= 0:
    raise ValueError("TOP_K must be greater than zero.")
if MAX_PREVIEW_CHARS <= 0:
    raise ValueError("MAX_PREVIEW_CHARS must be greater than zero.")
if not 0.0 <= MIN_SCORE <= 1.0:
    raise ValueError("MIN_SCORE must be between 0 and 1.")
if RERANKER not in {"lexical", "cross_encoder"}:
    raise ValueError("RERANKER must be either 'lexical' or 'cross_encoder'.")
if RERANK_CANDIDATES < TOP_K:
    raise ValueError("RERANK_CANDIDATES must be greater than or equal to TOP_K.")
if not CROSS_ENCODER_MODEL:
    raise ValueError("CROSS_ENCODER_MODEL must not be empty.")
if not PDFTOTEXT_BIN:
    raise ValueError("PDFTOTEXT_BIN must not be empty.")


def build_index(
    chunking_method=CHUNKING_METHOD,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    semantic_threshold=SEMANTIC_THRESHOLD,
    embedding=EMBEDDING,
    embedding_options=None,
):
    print("Loading build_index .....")
    if not PDF_FOLDER.is_dir():
        raise FileNotFoundError(f"PDF_FOLDER does not exist or is not a directory: {PDF_FOLDER}")

    chunks, sources = [], []
    pdfs = sorted(PDF_FOLDER.glob("*.pdf"))
    print(f"Found {len(pdfs)} PDF files in {PDF_FOLDER}")
    if not pdfs:
        raise FileNotFoundError(f"No PDF files found in PDF_FOLDER: {PDF_FOLDER}")

    # Only the semantic chunker takes a similarity threshold.
    options = {"threshold": semantic_threshold} if chunking_method == "semantic_chunk" else {}
    for pdf in pdfs:
        pdf_chunks = CHUNKERS[chunking_method](
            load_pdf(pdf, PDFTOTEXT_BIN),
            size=chunk_size,
            overlap=chunk_overlap,
            **options,
        )
        chunks.extend(pdf_chunks)
        sources.extend([pdf.name] * len(pdf_chunks))
        print(f"Loaded {pdf.name}: {len(pdf_chunks)} chunks")

    options = {"model_name": EMBEDDING_MODEL, **(embedding_options or {})}
    embedder = make_embedder(embedding, options).fit(chunks)
    chunk_vectors = embedder.embed_many(chunks)
    print(f"Indexed {len(chunks)} chunks with {embedding}, vector size {embedder.dim}\n")
    return embedder, chunk_vectors, chunks, sources


def answer(query, index):
    print("Loading answer .....")
    print(f"Query: {query}\n")
    results = retrieve(
        query,
        *index,
        k=TOP_K,
        min_score=MIN_SCORE,
        reranker=RERANKER,
        candidate_count=RERANK_CANDIDATES,
        cross_encoder_model=CROSS_ENCODER_MODEL,
    )
    if not results:
        print(
            "No relevant results found. "
            f"No matching indexed terms or scores below MIN_SCORE={MIN_SCORE:.3f}."
        )
        return

    for rank, (rerank_score, tfidf_score, source, text) in enumerate(results, 1):
        preview = text[:MAX_PREVIEW_CHARS]
        suffix = "..." if len(text) > MAX_PREVIEW_CHARS else ""
        print(
            f"[{rank}] rerank_score={rerank_score:.3f}  "
            f"tfidf_score={tfidf_score:.3f}  source={source}"
        )
        print(f"    {preview}{suffix}\n")


def main():
    print("Loading main ....")
    index = build_index()
    if len(sys.argv) > 1:
        answer(" ".join(sys.argv[1:]), index)
        return
    while True:
        try:
            query = input("Ask query (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"exit", "quit"}:
            break
        if query:
            answer(query, index)


if __name__ == "__main__":
    main()
