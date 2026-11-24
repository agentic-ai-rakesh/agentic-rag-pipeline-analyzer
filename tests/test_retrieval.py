"""Embeddings, FAISS vector store, search modes and retrieve() with reranking and filters."""

import numpy as np
import pytest

from conftest import CORPUS
from rag_pipeline.utils import embd, retrieve as retrieve_module, search_modes, vector_store
from rag_pipeline.utils.retrieve import retrieve

SOURCES = ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]


def _index(embedding="tfidf"):
    embedder = embd.make_embedder(embedding, {}).fit(CORPUS)
    return embedder, embedder.embed_many(CORPUS), list(CORPUS), list(SOURCES)


def _search(query, index, **kwargs):
    options = dict(k=2, min_score=0.05, reranker="none", candidate_count=10,
                   cross_encoder_model="unused")
    options.update(kwargs)
    return retrieve(query, *index, **options)


# ---------------------------------------------------------------- embeddings


@pytest.mark.parametrize("name", ["tfidf", "bag_of_words", "char_ngram_tfidf", "lsa"])
def test_local_embedders_give_unit_vectors(name):
    embedder, vectors, _, _ = _index(name)
    assert vectors.shape[0] == len(CORPUS) and vectors.shape[1] == embedder.dim
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_tfidf_unknown_words_give_a_zero_vector():
    embedder, _, _, _ = _index()
    assert not embedder.embed("zzz qqq").any()


def test_make_embedder_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown embedding"):
        embd.make_embedder("word2vec", {})


def test_sentence_transformer_embedder_with_mocked_model(monkeypatch):
    class FakeModel:
        def encode(self, texts, normalize_embeddings, batch_size):
            return np.array([[1.0, 0.0] if "faiss" in t.lower() else [0.0, 1.0] for t in texts])

        def get_sentence_embedding_dimension(self):
            return 2

    monkeypatch.setattr(embd, "_load_sentence_transformer", lambda name: FakeModel())
    embedder = embd.make_embedder("sentence_transformer", {}).fit(CORPUS)
    assert embedder.dim == 2
    assert embedder.embed("What is FAISS?").tolist() == [1.0, 0.0]


# ---------------------------------------------------------------- vector store (FAISS)


@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_faiss_index_finds_nearest_chunk(index_type):
    embedder, vectors, _, _ = _index()
    index, info = vector_store.build(vectors, index_type=index_type)
    assert info["vectors"] == len(CORPUS) and info["dimension"] == embedder.dim
    ids, scores = vector_store.search(index, embedder.embed("faiss vector store"), k=1)
    assert ids.tolist() == [1] and scores[0] > 0.3


def test_faiss_save_load_delete_roundtrip():
    _, vectors, chunks, sources = _index()
    index, _ = vector_store.build(vectors)
    paths = vector_store.save(index, "unit test/index", chunks, sources, {"embedding": {"embedding": "tfidf"}})
    assert paths["index"].endswith("unit_test_index.faiss")
    assert any(item["name"] == "unit_test_index" for item in vector_store.saved_indexes())
    loaded, meta, loaded_vectors = vector_store.load("unit_test_index")
    assert loaded.ntotal == len(chunks) and meta["chunks"] == chunks
    assert np.allclose(loaded_vectors, vectors.astype("float32"), atol=1e-5)
    assert set(vector_store.delete("unit_test_index")) == {"unit_test_index.faiss", "unit_test_index.json"}
    with pytest.raises(FileNotFoundError):
        vector_store.load("unit_test_index")


def test_build_rejects_unknown_index_type():
    _, vectors, _, _ = _index()
    with pytest.raises(ValueError, match="Unknown index type"):
        vector_store.build(vectors, index_type="annoy")


# ---------------------------------------------------------------- retrieve()


def test_retrieve_returns_the_relevant_chunk_first():
    results = _search("how does the retriever find relevant chunks?", _index())
    rerank_score, similarity, source, text = results[0]
    assert source == "a.pdf" and "retriever" in text
    assert len(results) <= 2


def test_retrieve_with_faiss_index_matches_full_scan():
    index = _index()
    faiss_index, _ = vector_store.build(index[1])
    with_faiss = _search("guardrails email", index, vector_index=faiss_index)
    full_scan = _search("guardrails email", index)
    assert [r[2] for r in with_faiss] == [r[2] for r in full_scan] and with_faiss[0][2] == "c.pdf"


def test_retrieve_with_mocked_embeddings(keyword_embedder):
    vectors = keyword_embedder.embed_many(CORPUS)
    results = _search("faiss vector", (keyword_embedder, vectors, list(CORPUS), list(SOURCES)))
    assert results[0][2] == "b.pdf"


def test_no_match_query_returns_nothing():
    assert _search("zebra quantum banana", _index()) == []


def test_empty_query_returns_nothing():
    assert _search("", _index()) == []


def test_min_score_filters_weak_matches():
    assert _search("retriever", _index(), min_score=0.99) == []


def test_keyword_search_finds_exact_word_bm25():
    results = _search("FAISS", _index(), search_mode="keyword")
    assert results[0][2] == "b.pdf"


def test_hybrid_search_fuses_dense_and_keyword():
    results = _search("faiss guardrails", _index(), search_mode="hybrid", k=3)
    assert {"b.pdf", "c.pdf"} <= {r[2] for r in results}


def test_lexical_reranker_prefers_chunk_covering_more_query_words():
    results = _search("faiss cosine similarity search", _index(), reranker="lexical")
    assert results[0][2] == "b.pdf" and results[0][0] == 1.0  # all query words covered


def test_mmr_reranker_skips_near_duplicates():
    chunks = [CORPUS[1], CORPUS[1] + " Again.", CORPUS[0]]
    embedder = embd.make_embedder("tfidf", {}).fit(chunks)
    index = (embedder, embedder.embed_many(chunks), chunks, ["x", "y", "z"])
    results = _search("faiss vector retriever", index, reranker="mmr", mmr_lambda=0.3, k=2,
                      min_score=0.0)
    assert {r[2] for r in results} == {"x", "z"} or {r[2] for r in results} == {"y", "z"}


def test_cross_encoder_reranker_with_mocked_model(monkeypatch):
    class FakeCrossEncoder:
        def predict(self, pairs):
            return [5.0 if "Guardrails" in text else 0.0 for _, text in pairs]

    monkeypatch.setattr(retrieve_module, "_load_cross_encoder", lambda name: FakeCrossEncoder())
    results = _search("chunks", _index(), reranker="cross_encoder", min_score=0.0, k=4)
    assert results[0][0] == 5.0 and results[0][2] == "c.pdf"


def test_unknown_reranker_raises():
    with pytest.raises(ValueError, match="Unsupported reranker"):
        _search("retriever", _index(), reranker="magic")


def test_duplicates_are_returned_once():
    chunks = [CORPUS[0], "  " + CORPUS[0].upper() + "  ", CORPUS[1]]
    embedder = embd.make_embedder("tfidf", {}).fit(chunks)
    results = _search("retriever language model", (embedder, embedder.embed_many(chunks), chunks,
                                                   ["a", "b", "c"]), k=3, min_score=0.0)
    texts = [" ".join(r[3].casefold().split()) for r in results]
    assert len(texts) == len(set(texts))


def test_max_per_source_and_low_quality_filters():
    chunks = ["retriever one two three four five", "retriever six seven eight nine ten",
              "retriever", "retriever eleven twelve thirteen fourteen"]
    embedder = embd.make_embedder("tfidf", {}).fit(chunks)
    report = {}
    results = _search("retriever", (embedder, embedder.embed_many(chunks), chunks,
                                    ["a", "a", "b", "b"]),
                      k=4, min_score=0.0, max_per_source=1, min_chunk_words=3, report=report)
    assert [r[2] for r in results] == ["a", "b"] or [r[2] for r in results] == ["b", "a"]
    assert report["low_quality_dropped"] == 1 and report["per_source_dropped"] == 1


def test_bm25_scores_zero_for_unshared_words():
    bm25 = search_modes.BM25(CORPUS)
    scores = bm25.scores("zebra")
    assert not scores.any()
