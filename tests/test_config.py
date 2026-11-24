"""
Settings checks in rag_pipeline/main_rag.py (they run at import) and the terminal
build_index() errors. Each bad setting is imported in a fresh Python process, so the
other tests keep the good settings.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import DATA_DIR

BACKEND = Path(__file__).resolve().parents[1] / "backend"


def _import_main_rag(**env):
    full_env = {**os.environ, **env}
    return subprocess.run([sys.executable, "-c", "import rag_pipeline.main_rag"], cwd=BACKEND,
                          env=full_env, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("env, message", [
    ({"CHUNK_SIZE": "100", "CHUNK_OVERLAP": "100"}, "CHUNK_OVERLAP must be at least zero and less than CHUNK_SIZE"),
    ({"CHUNK_SIZE": "abc"}, "CHUNK_SIZE must be an integer"),
    ({"CHUNKING_METHOD": "magic_chunk"}, "CHUNKING_METHOD must be one of"),
    ({"EMBEDDING": "word2vec"}, "EMBEDDING must be one of"),
    ({"TOP_K": "0"}, "TOP_K must be greater than zero"),
    ({"MIN_SCORE": "2"}, "MIN_SCORE must be between 0 and 1"),
    ({"RERANKER": "magic"}, "RERANKER must be either 'lexical' or 'cross_encoder'"),
    ({"TOP_K": "30", "RERANK_CANDIDATES": "20"}, "RERANK_CANDIDATES must be greater than or equal to TOP_K"),
])
def test_invalid_settings_fail_with_a_clear_message(env, message):
    result = _import_main_rag(**env)
    assert result.returncode != 0
    assert message in result.stderr


def test_valid_settings_import():
    assert _import_main_rag().returncode == 0


def test_build_index_without_pdfs_raises():
    from rag_pipeline import main_rag
    assert main_rag.PDF_FOLDER == (DATA_DIR / "docs").resolve()
    with pytest.raises(FileNotFoundError, match="No PDF files found"):
        main_rag.build_index()


def test_data_paths_are_relative_to_repo_root(monkeypatch):
    from utils import config
    monkeypatch.setenv("SOME_DIR", "some/folder")
    assert config.data_path("SOME_DIR", "x") == config.ROOT / "some/folder"
    monkeypatch.setenv("SOME_DIR", "/abs/folder")
    assert config.data_path("SOME_DIR", "x") == Path("/abs/folder")


def test_env_example_has_no_real_secrets():
    example = (BACKEND.parent / ".env.example").read_text()
    values = dict(line.split("=", 1) for line in example.splitlines()
                  if line and not line.startswith("#") and "=" in line)
    for key in ("OPENROUTER_API_KEY", "LANGSMITH_API_KEY"):
        assert values[key] == "", f"{key} must be empty in .env.example"
    assert "USERNAME:PASSWORD" in values["MONGO_URI"]
