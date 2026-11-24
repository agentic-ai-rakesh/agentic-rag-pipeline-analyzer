"""
One MongoDB client for the whole backend (it keeps a connection pool), used by the
chat history (rag_pipeline/chat/chat_store.py) and the products (product_search/store.py).
The connection string is MONGO_URI in the repo's .env.
"""

import os
from functools import lru_cache

from utils.config import ENV_FILE


class MongoNotConfigured(RuntimeError):
    """pymongo or MONGO_URI is missing; the message says how to fix it."""


@lru_cache(maxsize=1)
def _client(uri):
    from pymongo import MongoClient
    return MongoClient(uri, serverSelectionTimeoutMS=5000)


def get_client():
    try:
        import pymongo  # noqa: F401
    except ImportError as exc:
        raise MongoNotConfigured("pymongo is missing. Install it with: pip install pymongo") from exc
    uri = os.getenv("MONGO_URI")
    if not uri:
        raise MongoNotConfigured(f"MONGO_URI is not set. Add your MongoDB connection string to {ENV_FILE}.")
    return _client(uri)


def get_database(name):
    return get_client()[name]
