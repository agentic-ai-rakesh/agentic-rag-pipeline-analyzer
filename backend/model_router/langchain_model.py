"""
A LangChain chat model over the model router's client (LiteLLM), so the agents can build chains
like `ORCHESTRATOR_PROMPT | chat_model("gemini-lite")` while every call still goes
through one place: the same models (models.json), keys, timeouts and cost tracking.

The reply's response_metadata has model_id, name, usage, cost and seconds.
"""

from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from model_router.client import call
from model_router.registry import get_model

_ROLES = {"system": "system", "human": "user", "ai": "assistant"}


class RouterChatModel(BaseChatModel):
    """LangChain chat model for one model id from models.json."""

    model_id: str
    max_tokens: int = 400
    temperature: float = 0.0
    json_mode: bool = False

    @property
    def _llm_type(self) -> str:
        return "llm-router-litellm"

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        payload = [{"role": _ROLES.get(m.type, "user"), "content": m.content} for m in messages]
        text, usage, cost, seconds = call(
            self.model_id, payload, max_tokens=self.max_tokens, temperature=self.temperature,
            json_mode=self.json_mode)
        message = AIMessage(content=text, response_metadata={
            "model_id": self.model_id, "name": get_model(self.model_id)["name"],
            "usage": usage, "cost": cost, "seconds": round(seconds, 4)})
        return ChatResult(generations=[ChatGeneration(message=message)])


def chat_model(model_id, max_tokens=400, json_mode=True):
    return RouterChatModel(model_id=model_id, max_tokens=max_tokens, json_mode=json_mode)
