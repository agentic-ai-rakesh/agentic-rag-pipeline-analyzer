import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "me", "might",
    "more", "most", "my", "of", "on", "or", "our", "ours", "she",
    "should", "so", "than", "that", "the", "their", "theirs", "them",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "us", "very", "was", "we", "were", "what",
    "when", "where", "which", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours",
}


def tokenize(text: str) -> list[str]:
    return [
        word for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in STOP_WORDS
    ]


# Options each embedding uses, and their defaults.
DEFAULT_EMBEDDING_OPTIONS = {
    "stop_words": True,       # drop common words such as "the" and "is"
    "ngram_max": 1,           # 1 = single words, 2 = also word pairs, 3 = also triples
    "sublinear_tf": False,    # use 1 + log(count) instead of the raw count
    "char_n": 4,              # character n-gram length (char_ngram_tfidf)
    "dimensions": 100,        # number of LSA topics (lsa)
    "model_name": "sentence-transformers/all-MiniLM-L6-v2",  # sentence_transformer
}
EMBEDDING_PARAMS = {
    "tfidf": ["stop_words", "ngram_max", "sublinear_tf"],
    "bag_of_words": ["stop_words", "ngram_max"],
    "char_ngram_tfidf": ["char_n", "sublinear_tf"],
    "lsa": ["dimensions", "stop_words", "ngram_max", "sublinear_tf"],
    "sentence_transformer": ["model_name"],
}
SENTENCE_TRANSFORMER_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-small-en-v1.5",
]


class TfidfEmbedder:
    """Sparse vectors over words, word n-grams or character n-grams.

    With the defaults this is plain TF-IDF over single words without stop words.
    `use_idf=False` gives bag-of-words counts instead.
    """

    print("Loading TfidfEmbedder .....")

    def __init__(
        self,
        stop_words=True,
        ngram_max=1,
        sublinear_tf=False,
        use_idf=True,
        analyzer="word",
        char_n=4,
    ):
        self.stop_words = stop_words
        self.ngram_max = ngram_max
        self.sublinear_tf = sublinear_tf
        self.use_idf = use_idf
        self.analyzer = analyzer
        self.char_n = char_n

    def features(self, text: str) -> list[str]:
        if self.analyzer == "char":
            # Character n-grams over the cleaned text; tolerant of typos and word forms.
            cleaned = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
            n = self.char_n
            return [cleaned[i:i + n] for i in range(len(cleaned) - n + 1)]

        words = re.findall(r"[a-z0-9]+", text.lower())
        if self.stop_words:
            words = [word for word in words if word not in STOP_WORDS]
        grams = list(words)
        for n in range(2, self.ngram_max + 1):
            grams += [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
        return grams

    def fit(self, texts: list[str]):
        print("Inside TfidfEmbedder ... Tokenizes each chunk into lowercase words .....")
        docs = [set(self.features(text)) for text in texts]
        print("Inside TfidfEmbedder ... Builds a vocabulary of all unique words. .....")
        vocab = sorted(set().union(*docs))
        print(
            "Inside TfidfEmbedder ... Calculates an IDF weight for each word. "
            "Words appearing in many chunks get less weight; rarer words get more. ....."
        )
        self.index = {word: i for i, word in enumerate(vocab)}
        n = len(texts)
        df = Counter(word for doc in docs for word in doc)
        if self.use_idf:
            self.idf = np.array(
                [math.log((1 + n) / (1 + df[word])) + 1 for word in vocab]
            )
        else:
            self.idf = np.ones(len(vocab))
        print(f"Inside TfidfEmbedder ... Fitted {len(vocab)} words from {n} chunks. .....")
        print("self.idf:", self.idf)
        return self

    @property
    def dim(self) -> int:
        return len(self.index)

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(len(self.index))
        for word, count in Counter(self.features(text)).items():
            if word in self.index:
                vec[self.index[word]] = 1 + math.log(count) if self.sublinear_tf else count
        vec *= self.idf
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.array([self.embed(text) for text in texts])


class LsaEmbedder:
    """Latent semantic analysis: TF-IDF vectors reduced to dense topic vectors with SVD.

    Words that often appear together end up close, so chunks can match a query
    that uses related words rather than the exact same ones.
    """

    def __init__(self, dimensions=100, **tfidf_options):
        self.dimensions = dimensions
        self.tfidf = TfidfEmbedder(**tfidf_options)

    def fit(self, texts: list[str]):
        print("Inside LsaEmbedder ... Fitting TF-IDF, then reducing it with SVD .....")
        self.tfidf.fit(texts)
        matrix = self.tfidf.embed_many(texts)
        # Rows of vt are topic directions in word space, strongest first.
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        self.components = vt[:self.dimensions]
        print(f"Inside LsaEmbedder ... Kept {len(self.components)} topics. .....")
        return self

    @property
    def dim(self) -> int:
        return len(self.components)

    def embed(self, text: str) -> np.ndarray:
        vec = self.components @ self.tfidf.embed(text)
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.array([self.embed(text) for text in texts])


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "The sentence_transformer embedding requires sentence-transformers. "
            "Install it with: pip install -r requirements-cross-encoder.txt"
        ) from exc
    return SentenceTransformer(model_name)


class SentenceTransformerEmbedder:
    """Dense meaning-based vectors from a pretrained sentence-embedding model."""

    def __init__(self, model_name):
        self.model_name = model_name

    def fit(self, texts: list[str]):
        # Pretrained: nothing to learn from the chunks, just load the model.
        self.model = _load_sentence_transformer(self.model_name)
        return self

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        )


def make_embedder(name: str, options: dict):
    """Build an unfitted embedder by name, using only the options it supports."""
    if name not in EMBEDDING_PARAMS:
        raise ValueError(f"Unknown embedding: {name!r}")
    opts = {key: options.get(key, DEFAULT_EMBEDDING_OPTIONS[key]) for key in EMBEDDING_PARAMS[name]}
    if name == "tfidf":
        return TfidfEmbedder(**opts)
    if name == "bag_of_words":
        return TfidfEmbedder(use_idf=False, **opts)
    if name == "char_ngram_tfidf":
        return TfidfEmbedder(analyzer="char", **opts)
    if name == "lsa":
        return LsaEmbedder(**opts)
    return SentenceTransformerEmbedder(**opts)
