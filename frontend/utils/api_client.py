"""Where the FastAPI backend is (API_URL in the repo's .env) and how to read its errors."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")  # the repo root's .env
API_URL = os.getenv("API_URL", "http://localhost:8100").rstrip("/")


def error_detail(response):
    """The API's error message (FastAPI's "detail"), or the raw text."""
    try:
        return response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        return response.text
