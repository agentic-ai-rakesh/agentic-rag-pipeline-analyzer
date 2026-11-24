"""
One LLM call through LiteLLM, so every provider shares one API (completion, token
usage and cost). Every call is traced in LangSmith as llm:<model id>.
"""

import os
import time

from model_router.errors import LLMError
from model_router.registry import get_model
from utils import config  # noqa: F401  (loads the repo's .env)

# Use LiteLLM's bundled price list instead of downloading it on import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))
TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
# A local Ollama model can take a minute or more just to load on its first call.
LOCAL_TIMEOUT = float(os.getenv("LLM_LOCAL_TIMEOUT_SECONDS", "180"))
# Models marked "reasoning" in models.json: token floor and effort (low = fast, cheap).
REASONING_MIN_TOKENS = int(os.getenv("LLM_REASONING_MIN_TOKENS", "4000"))
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

_litellm = None


def warm_up():
    """LiteLLM, imported on first use (it takes a few seconds to load)."""
    global _litellm
    if _litellm is None:
        import litellm
        litellm.telemetry = False
        litellm.suppress_debug_info = True
        litellm.drop_params = True  # skip settings a provider doesn't support
        _litellm = litellm
    return _litellm


def call(model_id, messages, max_tokens=MAX_TOKENS, temperature=TEMPERATURE, json_mode=False):
    """One LiteLLM completion; returns (text, usage dict, cost in $ or None, seconds)."""
    model = get_model(model_id)
    kwargs = {"model": model["model"], "messages": messages, "max_tokens": max_tokens,
              "temperature": temperature, "timeout": TIMEOUT}
    if model.get("api_key_env"):
        key = os.getenv(model["api_key_env"])
        if not key:
            raise LLMError(f"{model['name']}: {model['api_key_env']} is not set in .env.")
        kwargs["api_key"] = key
    if model.get("api_base_env"):
        kwargs["api_base"] = os.getenv(model["api_base_env"], "http://localhost:11434")
        kwargs["timeout"] = LOCAL_TIMEOUT
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.get("reasoning"):
        # Reasoning models think before answering, and the thinking counts against
        # max_tokens: too small a budget returns an empty answer. Keep it short and roomy.
        kwargs["max_tokens"] = max(max_tokens, REASONING_MIN_TOKENS)
        kwargs["reasoning_effort"] = REASONING_EFFORT
    if model["model"].startswith("openrouter/"):  # ask OpenRouter to report the real charge
        kwargs["extra_body"] = {"usage": {"include": True}}
    litellm = warm_up()
    started = time.time()
    from lang_smith import tracing  # traced in LangSmith as llm:<model id>, with tokens and cost
    with tracing.span(f"llm:{model_id}", run_type="llm", inputs={"messages": messages},
                      metadata={"ls_provider": model["model"].split("/")[0],
                                "ls_model_name": model["model"], "model_id": model_id,
                                "tier": model["tier"], "family": model["family"]},
                      tags=["llm", model["tier"]]) as run:
        try:
            response = litellm.completion(**kwargs)
        except Exception as exc:  # LiteLLM maps provider errors to its own exceptions
            raise LLMError(f"{model['name']} failed: {str(exc)[:300]}") from exc
        seconds = time.time() - started
        _usage = getattr(response, "usage", None)
        _in, _out = getattr(_usage, "prompt_tokens", 0) or 0, getattr(_usage, "completion_tokens", 0) or 0
        _cost = getattr(_usage, "cost", None) if _usage else None
        run.add_metadata({"cost": _cost})
        run.end(outputs={
            "choices": [{"message": {"role": "assistant",
                                     "content": response.choices[0].message.content or ""}}],
            "usage_metadata": {"input_tokens": _in, "output_tokens": _out,
                               "total_tokens": _in + _out, "total_cost": _cost}})
    text = (response.choices[0].message.content or "").strip()
    if not text:  # e.g. a reasoning model used the whole budget thinking: let fallbacks take over
        reason = getattr(response.choices[0], "finish_reason", None)
        raise LLMError(f"{model['name']} returned an empty answer"
                       + (" (it ran out of tokens)" if reason == "length" else "") + ".")
    usage = getattr(response, "usage", None)
    usage = {"prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(usage, "completion_tokens", 0) or 0}
    # The charge OpenRouter reports; else LiteLLM's price list (0 for a local model).
    cost = getattr(response.usage, "cost", None) if getattr(response, "usage", None) else None
    if not cost:
        try:
            cost = litellm.completion_cost(completion_response=response) or None
        except Exception:
            cost = None
    if cost is None and model["model"].startswith(("ollama/", "ollama_chat/")):
        cost = 0.0
    return text, usage, cost, seconds
