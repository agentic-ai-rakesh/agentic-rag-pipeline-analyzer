"""
Settings every backend module shares: where the repo is, the one .env file at its
root, and data folders.

A relative data path in .env (VECTOR_STORE_DIR=vector_store, ANSWER_CACHE_DIR=...,
EVAL_SETS_DIR, PDF_FOLDER) is resolved from the repo root, so the data stays in
rag/vector_store/, rag/answer_cache/, rag/docs/ wherever the code lives.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]   # rag/ (backend/utils/config.py → rag/)
BACKEND = ROOT / "backend"
ENV_FILE = ROOT / ".env"
load_dotenv(ENV_FILE)


def data_path(env_name, default):
    """The folder named by `env_name` (or `default`), relative paths taken from the repo root."""
    path = Path(os.getenv(env_name, default)).expanduser()
    return path if path.is_absolute() else ROOT / path
