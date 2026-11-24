"""Ingestion (loaders) and the five chunking methods (rag_pipeline/utils/loaders.py, chunks.py)."""

import pytest

from conftest import make_docx
from rag_pipeline.utils import chunks, loaders


# ---------------------------------------------------------------- loaders


def test_load_docx_keeps_paragraphs(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_bytes(make_docx(["First paragraph.", "Second paragraph."]))
    assert loaders.load_file(path) == "First paragraph.\n\nSecond paragraph."


def test_load_file_rejects_unsupported_type(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("plain text")
    with pytest.raises(loaders.LoaderError, match="Unsupported file type .txt"):
        loaders.load_file(path)


def test_load_docx_rejects_a_file_that_is_not_docx(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(loaders.LoaderError, match="not a valid .docx"):
        loaders.load_file(path)


def test_load_pdf_error_is_a_loader_error(tmp_path):
    path = tmp_path / "missing.pdf"
    with pytest.raises(loaders.LoaderError, match="Could not read missing.pdf"):
        loaders.load_file(path, pdftotext_bin="no-such-pdftotext-binary")


def test_html_to_text_drops_scripts_and_navigation():
    html = ("<html><head><title>t</title></head><body><nav>Menu</nav>"
            "<h1>Title</h1><p>Body text.</p><script>var x = 1;</script></body></html>")
    text = loaders.html_to_text(html)
    assert "Title" in text and "Body text." in text
    assert "Menu" not in text and "var x" not in text


def test_load_url_needs_http_scheme():
    with pytest.raises(loaders.LoaderError, match="must start with http"):
        loaders.load_url("ftp://example.com/file.pdf")


# ---------------------------------------------------------------- chunking

WORDS = " ".join(f"w{i}" for i in range(25))


def test_fixed_size_chunk_windows_and_overlap():
    result = chunks.fixed_size_chunk(WORDS, size=10, overlap=2)
    assert [len(c.split()) for c in result] == [10, 10, 9]
    # Each chunk starts with the last 2 words of the one before.
    assert result[1].split()[:2] == result[0].split()[-2:]
    assert result[0].split()[0] == "w0" and result[-1].split()[-1] == "w24"


def test_fixed_size_chunk_empty_text():
    assert chunks.fixed_size_chunk("", size=10, overlap=2) == []


def test_sentence_based_chunk_groups_sentences():
    text = "One. Two! Three? Four. Five."
    assert chunks.sentence_based_chunk(text, size=2, overlap=1) == [
        "One. Two!", "Two! Three?", "Three? Four.", "Four. Five."]


def test_paragraph_chunk_splits_on_blank_lines():
    text = "Para one\nline two.\n\nPara two.\n\n\nPara three."
    assert chunks.paragraph_chunk(text, size=1, overlap=0) == [
        "Para one line two.", "Para two.", "Para three."]


def test_recursive_chunk_respects_size_and_keeps_all_words():
    text = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(7)) for p in range(6))
    result = chunks.recursive_chunk(text, size=15, overlap=0)
    assert all(len(c.split()) <= 15 for c in result)
    assert " ".join(result).split() == text.split()


def test_recursive_chunk_overlap_repeats_trailing_piece():
    text = "\n\n".join(" ".join(f"p{p}w{i}" for i in range(5)) for p in range(4))
    result = chunks.recursive_chunk(text, size=10, overlap=5)
    assert len(result) == 3
    assert result[1].startswith("p1w0")  # the last paragraph of chunk 1 starts chunk 2


def test_semantic_chunk_starts_new_chunk_on_topic_shift():
    text = ("Cats purr softly. Cats sleep often. Cats purr when they sleep. "
            "Rockets launch satellites. Rockets burn fuel quickly.")
    result = chunks.semantic_chunk(text, size=10, overlap=0, threshold=0.1)
    assert len(result) == 2
    assert result[0].startswith("Cats") and result[1].startswith("Rockets")


def test_semantic_chunk_empty_text():
    assert chunks.semantic_chunk("   ", size=5, overlap=0, threshold=0.1) == []
