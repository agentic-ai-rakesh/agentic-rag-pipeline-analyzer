"""
Stage 1, Document: upload a .pdf/.docx, a URL, PDFs in docs/ or a saved index.

    ask_source(session)    the form
    run_source(session, params)    the processing
"""

import re
import statistics

import numpy as np

from rag_pipeline import main_rag
from rag_pipeline.analyzer import advisor
from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.analyzer.session import PREVIEW_CHARS
from rag_pipeline.analyzer.session import STEP_NAMES
from rag_pipeline.utils import vector_store
from rag_pipeline.utils.embd import make_embedder
from rag_pipeline.utils.loaders import SUPPORTED_EXTENSIONS
from rag_pipeline.utils.loaders import load_file
from rag_pipeline.utils.loaders import load_url
from rag_pipeline.analyzer.stages.chunking import CHUNKING_METHODS
from rag_pipeline.analyzer.stages.retrieval import vocabulary


def ask_source(session):
    library = sorted(pdf.name for pdf in main_rag.PDF_FOLDER.glob("*.pdf"))
    saved = vector_store.saved_indexes()
    sources = [
        {"value": "upload", "label": "Upload a file", "help": ".pdf or .docx"},
        {"value": "url", "label": "Web URL", "help": "An HTML page, or a link to a .pdf/.docx"},
        {"value": "library", "label": "PDFs in docs/", "help": "Files already in PDF_FOLDER"},
    ]
    if saved:
        sources.append({"value": "saved_index", "label": "Saved index (vector store)",
                        "help": "Reuse a FAISS index saved earlier: skips chunking, embeddings "
                                "and the vector store, and continues at Evals."})
    return [
        form_field("source_type", "Where is the document?", "select", "upload", options=sources),
        form_field("saved_index", "Saved index", "select", saved[-1]["name"] if saved else "",
               show_if={"source_type": ["saved_index"]}, options=[
                   {"value": item["name"], "label": item["name"],
                    "help": f"{', '.join(item['documents'])[:120]} · {item['chunks']} chunks · "
                            f"{item['embedding']} · FAISS {item['index_type']}"}
                   for item in saved]),
        form_field("file", "File (.pdf or .docx)", "file", accept=sorted(SUPPORTED_EXTENSIONS),
               show_if={"source_type": ["upload"]}),
        form_field("url", "URL", "text", "", placeholder="https://example.com/article",
               required=True, show_if={"source_type": ["url"]}),
        # Nothing pre-selected: only files the user picks are processed.
        form_field("library_files", "PDFs to use", "multiselect", [],
               options=[{"value": name, "label": name} for name in library],
               required=True, show_if={"source_type": ["library"]}),
        form_field("auto_run", "Run all steps with the recommended values", "checkbox", False,
               help="Skips the questions for chunking, embeddings, vector store, evals and "
                    "guardrails: each runs with its ⭐ recommended values, and the flow stops "
                    "at Retrieval for your question. You can still Edit any step afterwards."),
    ]


def run_source(session, params, upload):
    documents = []
    session.data.pop("best_settings", None)  # a comparison belongs to the old document
    if params["source_type"] == "saved_index":
        return load_saved_index(session, params["saved_index"])
    if params["source_type"] == "upload":
        if upload is None:
            raise FlowError("Choose a .pdf or .docx file to upload.")
        filename, content = upload
        name = re.sub(r"[^\w.\- ]", "_", filename.rsplit("/", 1)[-1]) or "upload"
        suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if suffix not in SUPPORTED_EXTENSIONS:
            raise FlowError(f"{name}: only .pdf and .docx files are supported.")
        path = f"{session.folder}/{name}"
        with open(path, "wb") as handle:
            handle.write(content)
        documents.append({"name": name, "kind": suffix[1:],
                          "text": load_file(path, main_rag.PDFTOTEXT_BIN)})
    elif params["source_type"] == "url":
        url = params["url"].strip()
        text, kind = load_url(url, main_rag.PDFTOTEXT_BIN)
        documents.append({"name": url, "kind": kind, "text": text})
    else:
        if not params["library_files"]:
            raise FlowError("Pick at least one PDF from docs/.")
        available = {pdf.name: pdf for pdf in main_rag.PDF_FOLDER.glob("*.pdf")}
        for name in params["library_files"]:
            if name not in available:
                raise FlowError(f"{name} is not in {main_rag.PDF_FOLDER}.")
            documents.append({"name": name, "kind": "pdf",
                              "text": load_file(available[name], main_rag.PDFTOTEXT_BIN)})

    empty = [doc["name"] for doc in documents if not doc["text"].strip()]
    if empty:
        raise FlowError(f"No text could be extracted from: {', '.join(empty)} "
                        "(a scanned PDF needs OCR first).")
    session.data["documents"] = documents
    # Structure signals the advisor uses to recommend the next stages' settings.
    session.data["profiles"] = [advisor.profile_document(doc["text"], doc["kind"]) for doc in documents]
    words = sum(len(doc["text"].split()) for doc in documents)
    result = {
        "documents": [
            {"name": doc["name"], "kind": doc["kind"], "characters": len(doc["text"]),
             "words": len(doc["text"].split()), "preview": doc["text"][:PREVIEW_CHARS]}
            for doc in documents
        ],
        "total_words": words,
    }
    summary = (f"{documents[0]['name']}" if len(documents) == 1
               else f"{len(documents)} documents") + f" · {words:,} words"
    return result, summary


def load_saved_index(session, name):
    """Load a saved FAISS index and its chunks; submit() then skips to Evals."""
    try:
        index, meta, vectors = vector_store.load(name)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise FlowError(str(exc)) from exc
    settings, chunks, sources = meta["settings"], meta["chunks"], meta["sources"]
    embedding = dict(settings.get("embedding") or {})
    name_ = embedding.pop("embedding", "tfidf")
    try:  # the query embedder: refitting on the same chunks gives the same vocabulary
        embedder = make_embedder(name_, embedding).fit(chunks)
    except (RuntimeError, OSError) as exc:
        raise FlowError(f"Can't rebuild the {name_} embedder for this index: {exc}") from exc
    if embedder.dim != index.d:
        raise FlowError(f"The rebuilt {name_} embedder has {embedder.dim} dimensions but the "
                        f"index has {index.d}; rebuild the index from the document instead.")
    if vectors is None:
        vectors = embedder.embed_many(chunks)

    # The original documents (saved with the index), for the advisor and Compare settings.
    # Older indexes don't have them: rebuild each from its chunks (overlap repeats text).
    documents = [{"name": d["name"], "kind": d.get("kind", "pdf"), "text": d["text"]}
                 for d in meta.get("documents") or []]
    rebuilt = not documents
    for source in dict.fromkeys(sources) if rebuilt else []:
        text = "\n\n".join(c for c, s in zip(chunks, sources) if s == source)
        documents.append({"name": source, "kind": "index", "text": text})
    session.data["documents"] = documents
    session.data["profiles"] = [advisor.profile_document(d["text"], "pdf") for d in documents]
    session.data["_loaded"] = {"name": name, "settings": settings, "chunks": chunks,
                               "sources": sources, "embedder": embedder, "vectors": vectors,
                               "index": index}
    result = {
        "documents": [{"name": d["name"], "kind": "from saved index", "characters": len(d["text"]),
                       "words": len(d["text"].split()), "preview": d["text"][:PREVIEW_CHARS]}
                      for d in documents],
        "total_words": sum(len(d["text"].split()) for d in documents),
        "loaded_index": name,
    }
    if rebuilt:
        result["note"] = ("This index was saved without its documents' text, so it was rebuilt "
                          "from the chunks; with overlap, some text repeats. Re-save the index to "
                          "keep the original text.")
    return result, f"saved index {name} · {len(chunks)} chunks"


def finish_loaded_index(session):
    """Fill in chunking, embedding and vector store from a loaded index; go to Evals."""
    loaded = session.data.pop("_loaded")
    settings = loaded["settings"]
    session.data.update(chunks=loaded["chunks"], sources=loaded["sources"],
                        embedder=loaded["embedder"], vectors=loaded["vectors"], index=loaded["index"])
    text = "\n".join(doc["text"] for doc in session.data["documents"])
    session.data["abbreviations"] = advisor.find_abbreviations(text, vocabulary(session))
    chunking = settings.get("chunking") or {}
    embedding = settings.get("embedding") or {}
    index_info = dict(settings.get("index") or {})
    lengths = [len(c.split()) for c in loaded["chunks"]]
    session.results["chunking"] = {
        "method": chunking.get("method", "?"), "unit": CHUNKING_METHODS.get(
            chunking.get("method"), ("units",))[0], "chunks": len(lengths),
        "per_document": [{"name": d["name"], "chunks": loaded["sources"].count(d["name"])}
                         for d in session.data["documents"]],
        "words_per_chunk": {"min": min(lengths), "avg": round(statistics.mean(lengths), 1),
                            "max": max(lengths)},
        "preview": [{"index": i, "source": loaded["sources"][i], "words": lengths[i],
                     "text": loaded["chunks"][i][:PREVIEW_CHARS]} for i in range(min(3, len(lengths)))],
        "from_saved_index": loaded["name"]}
    session.results["embedding"] = {
        "embedding": embedding.get("embedding", "?"),
        "options": {k: v for k, v in embedding.items() if k != "embedding"},
        "vector_size": loaded["embedder"].dim, "chunks_embedded": len(lengths),
        "avg_nonzero_values": round(float(np.mean(np.count_nonzero(loaded["vectors"], axis=1))), 1),
        "seconds": 0.0, "from_saved_index": loaded["name"]}
    session.results["vector_store"] = {
        **index_info, "vectors": loaded["index"].ntotal, "dimension": loaded["index"].d,
        "recall_at_10": vector_store.recall_against_exact(loaded["index"], loaded["vectors"]),
        "build_seconds": 0.0, "size_bytes": int(vector_store.faiss.serialize_index(loaded["index"]).size),
        "loaded_from": loaded["name"]}
    session.summaries["chunking"] = f"{chunking.get('method', '?')} · {len(lengths)} chunks (saved index)"
    session.summaries["embedding"] = f"{embedding.get('embedding', '?')} · vector size {loaded['embedder'].dim} (saved index)"
    session.summaries["vector_store"] = f"FAISS {index_info.get('index_type', '?')} · loaded {loaded['name']}"
    session.params["chunking"] = chunking
    session.params["embedding"] = embedding
    session.params["vector_store"] = {"index_type": index_info.get("index_type", "flat"),
                                      "save": False, "name": loaded["name"]}
    session.current = STEP_NAMES.index("evals")
