import re
import subprocess
from pathlib import Path


def load_pdf(path: Path, pdftotext_bin: str) -> str:
    result = subprocess.run(
        [pdftotext_bin, "-layout", str(path), "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout
def fixed_size_chunk(text: str, size: int, overlap: int) -> list[str]:
    """Split text into fixed-size word windows with word overlap."""
    print("Loading fixed_size_chunk .....")
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def sentence_based_chunk(text: str, size: int, overlap: int) -> list[str]:
    """Group sentences into fixed-size windows with sentence overlap."""
    print("Loading sentence_based_chunk .....")
    normalized_text = " ".join(text.split())
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized_text)
        if sentence.strip()
    ]
    step = size - overlap
    chunks = []
    for start in range(0, len(sentences), step):
        piece = sentences[start:start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(sentences):
            break
    return chunks


def paragraph_chunk(text: str, size: int, overlap: int) -> list[str]:
    """Group paragraphs (blocks separated by blank lines) with paragraph overlap."""
    print("Loading paragraph_chunk .....")
    paragraphs = [
        " ".join(block.split())
        for block in re.split(r"\n\s*\n", text)
        if block.strip()
    ]
    step = size - overlap
    chunks = []
    for start in range(0, len(paragraphs), step):
        piece = paragraphs[start:start + size]
        if piece:
            chunks.append(" ".join(piece))
        if start + size >= len(paragraphs):
            break
    return chunks


# Tried in order: paragraphs, lines, sentences, then single words.
RECURSIVE_SEPARATORS = [r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]


def _recursive_split(text: str, size: int, separators: list[str]) -> list[str]:
    """Split text on the first separator, recursing into pieces still over `size` words."""
    if len(text.split()) <= size:
        return [text]
    if not separators:
        words = text.split()
        return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]

    pieces = []
    for part in re.split(separators[0], text):
        if not part.strip():
            continue
        if len(part.split()) <= size:
            pieces.append(part)
        else:
            pieces.extend(_recursive_split(part, size, separators[1:]))
    return pieces


def recursive_chunk(text: str, size: int, overlap: int) -> list[str]:
    """Split on the largest natural boundary that fits, then merge pieces up to `size` words.

    Neighbouring chunks share trailing pieces totalling at most `overlap` words.
    """
    print("Loading recursive_chunk .....")
    pieces = [
        " ".join(piece.split())
        for piece in _recursive_split(text, size, RECURSIVE_SEPARATORS)
    ]

    chunks = []
    current = []
    current_words = 0
    for piece in pieces:
        piece_words = len(piece.split())
        if current and current_words + piece_words > size:
            chunks.append(" ".join(current))
            # Keep trailing pieces for overlap, as long as the new piece still fits.
            while current and (
                current_words > overlap or current_words + piece_words > size
            ):
                current_words -= len(current.pop(0).split())
        current.append(piece)
        current_words += piece_words
    if current:
        chunks.append(" ".join(current))
    return chunks


def semantic_chunk(text: str, size: int, overlap: int, threshold: float) -> list[str]:
    """Group consecutive sentences while they stay similar to the chunk built so far.

    A new chunk starts when the next sentence's cosine similarity to the current
    chunk drops below `threshold`, or when the chunk reaches `size` sentences.
    Similarity uses TF-IDF vectors fitted on this document's sentences.
    `overlap` is not used: chunk boundaries come from topic shifts.
    """
    print("Loading semantic_chunk .....")
    from rag_pipeline.utils.embd import TfidfEmbedder

    normalized_text = " ".join(text.split())
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", normalized_text)
        if sentence.strip()
    ]
    if not sentences:
        return []

    embedder = TfidfEmbedder().fit(sentences)
    chunks = []
    current = [sentences[0]]
    for sentence in sentences[1:]:
        sentence_vector = embedder.embed(sentence)
        # Sentences with no indexed words (e.g. "2.") carry no topic signal; keep them.
        if sentence_vector.any() and len(current) < size:
            similarity = float(embedder.embed(" ".join(current)) @ sentence_vector)
            same_topic = similarity >= threshold
        else:
            same_topic = len(current) < size
        if same_topic:
            current.append(sentence)
        else:
            chunks.append(" ".join(current))
            current = [sentence]
    chunks.append(" ".join(current))
    return chunks
