"""
FAISS vector store for the RAG flow: builds an index over the chunk embeddings,
searches it, and saves it to disk.

Similarity is cosine: vectors are L2-normalized and the index uses inner product.

    flat   IndexFlatIP      exact; compares the query with every vector
    hnsw   IndexHNSWFlat    graph of neighbours; approximate, fast for large sets
    ivf    IndexIVFFlat     clusters (nlist) searched nprobe at a time; approximate

A saved index is two files in VECTOR_STORE_DIR (default vector_store/):
    <name>.faiss   the FAISS index
    <name>.json    the chunks, their sources and the settings used to build it
"""

import json
import re
import time

import numpy as np

try:
    import faiss
except ImportError:  # reported when the vector store stage runs
    faiss = None

from utils.config import data_path

VECTOR_STORE_DIR = data_path("VECTOR_STORE_DIR", "vector_store")  # rag/vector_store/

INDEX_TYPES = {
    "flat": "Exact search: compares the question with every chunk vector. Best up to "
            "~10,000 chunks.",
    "hnsw": "HNSW graph: approximate, very fast on large sets; M = links per vector, "
            "efSearch = how widely each search looks.",
    "ivf": "IVF clusters: groups vectors into nlist clusters and searches nprobe of them; "
           "approximate, low memory for very large sets.",
}


def require_faiss():
    if faiss is None:
        raise RuntimeError("FAISS is not installed. Install it with: pip install faiss-cpu")


def _prepare(vectors):
    """float32, contiguous and L2-normalized, as FAISS inner-product search expects."""
    array = np.ascontiguousarray(vectors, dtype="float32")
    if array.ndim == 1:
        array = array.reshape(1, -1)
    faiss.normalize_L2(array)
    return array


def build(vectors, index_type="flat", hnsw_m=32, ef_search=64, nlist=None, nprobe=None):
    """Build a FAISS index over `vectors`; returns (index, info)."""
    require_faiss()
    data = _prepare(vectors)
    count, dim = data.shape
    started = time.time()
    info = {"index_type": index_type, "vectors": count, "dimension": dim,
            "metric": "cosine (inner product on normalized vectors)"}
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, int(hnsw_m), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = int(ef_search)
        info.update(hnsw_m=int(hnsw_m), ef_search=int(ef_search))
    elif index_type == "ivf":
        nlist = int(min(nlist or max(1, round(count ** 0.5)), count))
        nprobe = int(min(nprobe or default_nprobe(nlist), nlist))
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(data)
        index.nprobe = nprobe
        info.update(nlist=nlist, nprobe=nprobe)
        if count < 39 * nlist:  # FAISS's own minimum for training the clusters
            info["warning"] = (f"IVF needs about {39 * nlist} vectors to learn {nlist} clusters; "
                               f"with {count} the clusters are rough and recall drops. "
                               "Use flat for small sets.")
    else:
        raise ValueError(f"Unknown index type: {index_type!r}")
    index.add(data)
    info["build_seconds"] = round(time.time() - started, 3)
    info["size_bytes"] = int(faiss.serialize_index(index).size)
    return index, info


def default_nprobe(nlist):
    """Clusters to search: half of a small nlist, a quarter of a large one."""
    return max(1, -(-nlist // 2) if nlist <= 16 else nlist // 4)


def search(index, query_vector, k):
    """Top-k (ids, scores) for one query vector; ids of -1 (no result) are dropped."""
    require_faiss()
    scores, ids = index.search(_prepare(query_vector), int(k))
    keep = ids[0] != -1
    return ids[0][keep], scores[0][keep]


def recall_against_exact(index, vectors, k=10, samples=50, seed=0):
    """
    Share of the exact top-k neighbours the index also returns, using random
    chunk vectors as queries. 1.0 for flat; approximate indexes may be lower.
    """
    data = _prepare(vectors)
    count = len(data)
    k = min(k, count)
    rng = np.random.default_rng(seed)
    picks = rng.choice(count, size=min(samples, count), replace=False)
    exact = np.argsort(-(data[picks] @ data.T), axis=1)[:, :k]
    _, found = index.search(data[picks], k)
    hits = sum(len(set(e) & set(f[f != -1])) for e, f in zip(exact, found))
    return round(hits / (len(picks) * k), 3)


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")[:60] or "index"


def save(index, name, chunks, sources, settings, documents=None):
    """
    Write <name>.faiss and <name>.json; returns their paths. `documents`
    ([{"name", "text"}]) keeps the original text, so a reloaded index can be
    re-chunked (e.g. by Compare settings) from the real documents.
    """
    require_faiss()
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    name = safe_name(name)
    index_path = VECTOR_STORE_DIR / f"{name}.faiss"
    meta_path = VECTOR_STORE_DIR / f"{name}.json"
    faiss.write_index(index, str(index_path))
    meta_path.write_text(json.dumps({"settings": settings, "chunks": chunks, "sources": sources,
                                     "documents": documents or []}, ensure_ascii=False))
    return {"index": str(index_path), "metadata": str(meta_path)}


def saved_indexes():
    """[{name, documents, chunks, embedding, index_type}] for every saved index."""
    found = []
    for meta_path in sorted(VECTOR_STORE_DIR.glob("*.json")) if VECTOR_STORE_DIR.is_dir() else []:
        if not meta_path.with_suffix(".faiss").is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except ValueError:
            continue
        settings = meta.get("settings", {})
        found.append({"name": meta_path.stem, "documents": settings.get("documents", []),
                      "chunks": len(meta.get("chunks", [])),
                      "embedding": settings.get("embedding", {}).get("embedding", "?"),
                      "index_type": settings.get("index", {}).get("index_type", "?")})
    return found


def load(name):
    """Read a saved index and its metadata; returns (index, metadata, vectors or None)."""
    require_faiss()
    name = safe_name(name)
    index_path, meta_path = VECTOR_STORE_DIR / f"{name}.faiss", VECTOR_STORE_DIR / f"{name}.json"
    if not (index_path.is_file() and meta_path.is_file()):
        raise FileNotFoundError(f"No saved index named {name!r} in {VECTOR_STORE_DIR}.")
    index = faiss.read_index(str(index_path))
    meta = json.loads(meta_path.read_text())
    try:  # the stored vectors, so they need not be computed again
        if hasattr(index, "make_direct_map"):  # IVF indexes need a map to look vectors up
            index.make_direct_map()
        vectors = index.reconstruct_n(0, index.ntotal)
    except RuntimeError:
        vectors = None
    return index, meta, vectors


def delete(name):
    """
    Delete a saved index from disk: <name>.faiss, <name>.json and <name>.pipeline.json.
    Returns the files removed; raises FileNotFoundError if there is no such index.
    """
    name = safe_name(name)
    files = [VECTOR_STORE_DIR / f"{name}{ext}" for ext in (".faiss", ".json", ".pipeline.json")]
    if not files[0].is_file() and not files[1].is_file():
        raise FileNotFoundError(f"No saved index named {name!r} in {VECTOR_STORE_DIR}.")
    removed = []
    for path in files:
        if path.is_file():
            path.unlink()
            removed.append(path.name)
    return removed
