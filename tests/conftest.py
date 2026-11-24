"""
Shared test setup. Tests never need real API keys, MongoDB, Ollama, LangSmith or the network:

- the settings below are set before any backend module is imported, so the repo's own
  .env (loaded with override=False) cannot replace them;
- data folders (vector store, answer cache, eval sets, PDFs) point to a temp folder,
  so the real vector_store/ and answer_cache/ are never touched;
- LiteLLM is replaced by FakeLiteLLM (fake_llm fixture), and Ollama discovery returns
  nothing, so no HTTP request is made.
"""

import io
import os
import tempfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

_DATA = Path(tempfile.mkdtemp(prefix="rag_tests_"))
for _folder in ("vector_store", "answer_cache", "eval_sets", "docs"):
    (_DATA / _folder).mkdir()

os.environ.update({
    "VECTOR_STORE_DIR": str(_DATA / "vector_store"),
    "ANSWER_CACHE_DIR": str(_DATA / "answer_cache"),
    "EVAL_SETS_DIR": str(_DATA / "eval_sets"),
    "PDF_FOLDER": str(_DATA / "docs"),
    "ANSWER_CACHE_MODE": "none",      # the semantic cache would load a sentence-transformers model
    "LANGSMITH_TRACING": "false",
    "LANGSMITH_API_KEY": "",
    "OPENROUTER_API_KEY": "",         # no key: tests that need one set a fake one
    "OLLAMA_URL": "http://127.0.0.1:9",
    "MONGO_URI": "",
    "GUARDRAILS_ENABLED": "true",
    "GUARDRAIL_ENGINE": "builtin",
})

DATA_DIR = _DATA

CORPUS = [
    "Retrieval augmented generation combines a retriever with a language model. "
    "The retriever finds relevant chunks from your documents and the model answers from them.",
    "FAISS is a vector store library. It indexes embedding vectors for fast cosine similarity "
    "search over many chunks.",
    "Guardrails check each question for prompt injection and mask personal data such as "
    "email addresses before searching.",
    "Chunking splits a long document into smaller overlapping pieces so each chunk fits the "
    "embedding model and stays on one topic.",
]


def make_docx(paragraphs):
    """A minimal .docx (only word/document.xml), enough for loaders.load_docx."""
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = f'<?xml version="1.0"?><w:document xmlns:w="{ns}"><w:body>{body}</w:body></w:document>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


class FakeLiteLLM:
    """Stands in for the litellm module: records each completion() call and returns `reply`."""

    def __init__(self, reply="Answer from the context [1]."):
        self.reply = reply  # a string, an Exception to raise, or a callable(kwargs) -> either
        self.calls = []

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.reply(kwargs) if callable(self.reply) else self.reply
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=7, cost=0.0001))

    def completion_cost(self, completion_response):
        return 0.0


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    """Model discovery never calls a local Ollama server."""
    from model_router import registry
    monkeypatch.setattr(registry, "_ollama_models", lambda: set())


@pytest.fixture
def fake_llm(monkeypatch):
    """LiteLLM replaced by FakeLiteLLM, with a fake OpenRouter key so cloud models are usable."""
    from model_router import client
    fake = FakeLiteLLM()
    monkeypatch.setattr(client, "warm_up", lambda: fake)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    return fake


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")


class KeywordEmbedder:
    """
    A mocked embedding model: one dimension per vocabulary word, L2-normalized counts.
    Deterministic and offline, with the same fit / embed / embed_many / dim interface as
    the real embedders in rag_pipeline/utils/embd.py.
    """

    def __init__(self, vocabulary):
        self.vocabulary = list(vocabulary)

    def fit(self, texts):
        return self

    @property
    def dim(self):
        return len(self.vocabulary)

    def embed(self, text):
        import numpy as np
        words = text.lower().replace(".", " ").replace(",", " ").split()
        vec = np.array([float(words.count(w)) for w in self.vocabulary])
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_many(self, texts):
        import numpy as np
        return np.array([self.embed(t) for t in texts])


@pytest.fixture
def keyword_embedder():
    return KeywordEmbedder(["retriever", "faiss", "vector", "guardrails", "email", "chunking",
                            "chunk", "embedding", "language", "model"])
