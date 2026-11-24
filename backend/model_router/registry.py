"""
The models the router can use (models.json next to this file): ChatGPT, Claude, Gemini
and Llama, each in a lite tier (fast, cheap) and a large tier (stronger reasoning).
Cloud models go through OpenRouter (OPENROUTER_API_KEY); Llama lite runs on Ollama.
A model is usable when its key is set (or, for Ollama, the model is pulled).
"""

import json
import os
from pathlib import Path

from model_router.errors import LLMError
from utils import config  # noqa: F401  (loads the repo's .env)

MODELS_FILE = Path(__file__).resolve().parent / "models.json"


def load_models():
    models = json.loads(MODELS_FILE.read_text())
    ids = [m["id"] for m in models]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{MODELS_FILE.name}: model ids must be unique.")
    return models


def _ollama_models():
    import requests
    try:
        url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        tags = requests.get(f"{url}/api/tags", timeout=2).json()
        return {m["name"] for m in tags.get("models", [])}
    except Exception:
        return set()


def list_models():
    """Every model with `available` and, if not, `why` (missing key, Ollama model not pulled)."""
    pulled = None
    out = []
    for model in load_models():
        item = {k: model[k] for k in ("id", "name", "family", "tier", "description")}
        if model["model"].startswith(("ollama/", "ollama_chat/")):
            pulled = _ollama_models() if pulled is None else pulled
            name = model["model"].split("/", 1)[1]
            item["available"] = name in pulled
            item["why"] = "" if item["available"] else f"Ollama model {name} is not pulled or Ollama is off"
        else:
            item["available"] = bool(os.getenv(model["api_key_env"]))
            item["why"] = "" if item["available"] else f"{model['api_key_env']} is not set in .env"
        out.append(item)
    return out


def get_model(model_id):
    for model in load_models():
        if model["id"] == model_id:
            return model
    raise LLMError(f"Unknown model {model_id!r}; see models.json.")
