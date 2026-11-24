"""
Stage 2, Chunking: the five chunking methods and their sizes.

    ask_chunking(session)    the form
    run_chunking(session, params)    the processing
"""

import statistics


from rag_pipeline import main_rag
from rag_pipeline.analyzer import advisor
from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.analyzer.session import PREVIEW_CHARS
from rag_pipeline.analyzer.stages.retrieval import vocabulary


CHUNKING_METHODS = {
    "fixed_size_chunk": ("words", 120, 30, "Every N words, with an overlap of M words."),
    "sentence_based_chunk": ("sentences", 5, 1, "Every N sentences."),
    "paragraph_chunk": ("paragraphs", 2, 0, "Every N paragraphs (blocks between blank lines)."),
    "recursive_chunk": ("words", 120, 20, "Splits on paragraphs, lines, sentences, then words "
                        "until each piece fits; merges pieces up to N words."),
    "semantic_chunk": ("sentences", 10, 0, "Adds sentences while they stay similar to the "
                       "chunk; starts a new chunk when similarity drops below the threshold."),
}


def ask_chunking(session):
    methods = list(CHUNKING_METHODS)
    # The method set in .env starts with the .env size and overlap.
    sizes = {m: CHUNKING_METHODS[m][1] for m in methods}
    overlaps = {m: CHUNKING_METHODS[m][2] for m in methods}
    sizes[main_rag.CHUNKING_METHOD] = main_rag.CHUNK_SIZE
    overlaps[main_rag.CHUNKING_METHOD] = main_rag.CHUNK_OVERLAP
    return [
        form_field("method", "Chunking method", "select", main_rag.CHUNKING_METHOD, options=[
            {"value": name, "label": name, "help": f"Size in {unit}. {help_}"}
            for name, (unit, _, _, help_) in CHUNKING_METHODS.items()
        ]),
        form_field("size", "Chunk size (words, sentences or paragraphs, per method)", "number",
               120, min=1, max=5000, step=1, integer=True,
               default_by={"method": sizes}),
        form_field("overlap", "Chunk overlap (same unit as size)", "number", 0, min=0, max=4999,
               step=1, integer=True, show_if={"method": [m for m in methods if m != "semantic_chunk"]},
               default_by={"method": overlaps}),
        form_field("threshold", "Similarity threshold", "slider", main_rag.SEMANTIC_THRESHOLD,
               min=0.0, max=1.0, step=0.01, show_if={"method": ["semantic_chunk"]},
               help="Lower = bigger chunks, higher = more splits."),
    ]


def run_chunking(session, params):
    method, size = params["method"], params["size"]
    overlap = params.get("overlap", 0)
    if overlap >= size:
        raise FlowError("Chunk overlap must be less than chunk size.")
    extra = {"threshold": params["threshold"]} if method == "semantic_chunk" else {}

    chunks, sources, per_document = [], [], []
    for doc in session.data["documents"]:
        doc_chunks = main_rag.CHUNKERS[method](doc["text"], size=size, overlap=overlap, **extra)
        chunks.extend(doc_chunks)
        sources.extend([doc["name"]] * len(doc_chunks))
        per_document.append({"name": doc["name"], "chunks": len(doc_chunks)})
    if not chunks:
        raise FlowError("The chunker produced no chunks; try a smaller size.")
    session.data.update(chunks=chunks, sources=sources)
    # Caches built from the old chunks (requery vocabulary, text -> index).
    session.data.pop("vocabulary", None)
    session.data.pop("chunk_index", None)
    # Abbreviations the document defines or uses, for expand_abbreviations.
    text = "\n".join(doc["text"] for doc in session.data["documents"])
    session.data["abbreviations"] = advisor.find_abbreviations(text, vocabulary(session))

    lengths = [len(chunk.split()) for chunk in chunks]
    result = {
        "method": method,
        "unit": CHUNKING_METHODS[method][0],
        "chunks": len(chunks),
        "per_document": per_document,
        "words_per_chunk": {"min": min(lengths), "avg": round(statistics.mean(lengths), 1),
                            "max": max(lengths)},
        "preview": [{"index": i, "source": sources[i], "words": lengths[i],
                     "text": chunks[i][:PREVIEW_CHARS]} for i in range(min(3, len(chunks)))],
    }
    return result, f"{method} · {len(chunks)} chunks · avg {result['words_per_chunk']['avg']} words"
