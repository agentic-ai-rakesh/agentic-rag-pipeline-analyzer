"""
Stage 4, Vector store: the FAISS index, saved to disk or not.

    ask_vector_store(session)    the form
    run_vector_store(session, params)    the processing
"""

import re


from rag_pipeline.analyzer.forms import form_field
from rag_pipeline.analyzer.forms import form_options
from rag_pipeline.analyzer.session import FlowError
from rag_pipeline.utils import vector_store


def default_index_name(session):
    docs = session.data["documents"]
    if len(docs) > 1:
        return f"docs_{len(docs)}"
    name = docs[0]["name"]
    if re.match(r"^https?://", name):
        host_and_path = re.sub(r"^https?://(www\.)?", "", name).rstrip("/")
        return vector_store.safe_name(host_and_path.replace("/", "_"))
    return vector_store.safe_name(name.rsplit(".", 1)[0])


def ask_vector_store(session):
    count = len(session.data["chunks"])
    nlist = max(1, round(count ** 0.5))
    ivf = {"index_type": ["ivf"]}
    return [
        form_field("index_type", "FAISS index type", "select", "flat",
               options=form_options(vector_store.INDEX_TYPES)),
        form_field("hnsw_m", "HNSW links per vector (M)", "number", 32, min=4, max=128, integer=True,
               show_if={"index_type": ["hnsw"]}, help="More links: better recall, more memory."),
        form_field("ef_search", "HNSW efSearch", "number", 64, min=8, max=1024, integer=True,
               show_if={"index_type": ["hnsw"]}, help="Larger: better recall, slower search."),
        form_field("nlist", "IVF clusters (nlist)", "number", nlist, min=1, max=max(1, count),
               integer=True, show_if=ivf, help="About √(number of vectors) is typical."),
        form_field("nprobe", "IVF clusters searched (nprobe)", "number", vector_store.default_nprobe(nlist), min=1,
               max=max(1, count), integer=True, show_if=ivf,
               help="More clusters: better recall, slower search."),
        form_field("save", "Save the index to disk", "checkbox", True,
               help=f"Writes <name>.faiss and <name>.json to {vector_store.VECTOR_STORE_DIR}"),
        form_field("name", "Index name", "text", default_index_name(session), required=True,
               show_if={"save": [True]}),
    ]


def run_vector_store(session, params):
    vectors = session.data["vectors"]
    try:
        index, info = vector_store.build(
            vectors, params["index_type"], hnsw_m=params.get("hnsw_m", 32),
            ef_search=params.get("ef_search", 64), nlist=params.get("nlist"),
            nprobe=params.get("nprobe"))
    except RuntimeError as exc:  # faiss-cpu not installed
        raise FlowError(str(exc)) from exc
    session.data["index"] = index
    info["recall_at_10"] = vector_store.recall_against_exact(index, vectors)
    if params["save"]:
        settings = {
            "documents": [doc["name"] for doc in session.data["documents"]],
            "chunking": session.params.get("chunking", {}),
            "embedding": session.params.get("embedding", {}),
            "index": {k: v for k, v in info.items() if k not in ("build_seconds", "size_bytes")},
        }
        info["saved"] = vector_store.save(
            index, params["name"], session.data["chunks"], session.data["sources"], settings,
            documents=[{"name": d["name"], "kind": d["kind"], "text": d["text"]}
                       for d in session.data["documents"]])
    summary = f"FAISS {info['index_type']} · {info['vectors']} vectors · {info['dimension']} dims"
    return info, summary + (" · saved" if params["save"] else "")
