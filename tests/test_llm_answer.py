"""
Answer generation with a mocked LLM (FakeLiteLLM) and mocked embeddings: the model
router (client.call, route, rules) and chat/llm_answer.py. No network, no real key.
"""

import pytest

import model_router
from conftest import CORPUS
from model_router import LLMError, client, router
from rag_pipeline.chat import llm_answer
from rag_pipeline.utils.retrieve import retrieve

CONTEXTS = [{"rank": 1, "source": "Jane_Doe_CV.pdf", "text": "Jane has 8 years of Python."},
            {"rank": 2, "source": "notes.pdf", "text": "FAISS indexes vectors."}]


def _manual(model_id="gemini-lite"):
    return model_router.decision_for(model_id, "test", mode="manual", by="user")


def _messages_text(call_kwargs):
    return "\n".join(m["content"] for m in call_kwargs["messages"])


def test_answer_from_retrieved_chunks_with_mocked_embeddings_and_llm(fake_llm, keyword_embedder):
    sources = ["a.pdf", "b.pdf", "c.pdf", "d.pdf"]
    results = retrieve("faiss vector", keyword_embedder, keyword_embedder.embed_many(CORPUS),
                       list(CORPUS), sources, k=2, min_score=0.1, reranker="none",
                       candidate_count=10, cross_encoder_model="unused")
    contexts = [{"rank": i, "source": src, "text": text}
                for i, (_, _, src, text) in enumerate(results, 1)]
    fake_llm.reply = "FAISS is a vector store library [1]."

    reply = llm_answer.answer("what is faiss?", contexts, _manual())

    assert reply["text"] == "FAISS is a vector store library [1]."
    assert reply["model"] == "gemini-lite" and reply["usage"] == {"prompt_tokens": 42, "completion_tokens": 7}
    sent = fake_llm.calls[0]
    assert sent["model"] == "openrouter/google/gemini-3.5-flash-lite"
    assert sent["api_key"] == "test-key-not-real"
    text = _messages_text(sent)
    assert "[1] (source: b.pdf)" in text and "Question: what is faiss?" in text
    assert "Cite the chunks you use as [1], [2]" in text


def test_sources_are_aliased_when_pii_was_masked(fake_llm):
    llm_answer.answer("experience?", CONTEXTS, _manual(), protected=["PERSON"], partial=True)
    text = _messages_text(fake_llm.calls[0])
    assert "Jane_Doe_CV.pdf" not in text and "(source: Document 1)" in text
    assert "Masked for privacy" in text and "Retrieval confidence is low" in text


def test_auto_mode_falls_back_to_next_model_of_the_tier(fake_llm):
    fake_llm.reply = lambda kw: (RuntimeError("provider down") if "gemini" in kw["model"]
                                 else "Answer [1].")
    decision = model_router.decision_for("gemini-lite", "test", mode="auto", by="rules")
    reply = llm_answer.answer("q", CONTEXTS, decision)
    assert reply["model"] == "chatgpt-lite" and reply["fallback_from"] == "gemini-lite"
    assert "provider down" in reply["errors"][0]


def test_manual_mode_does_not_fall_back(fake_llm):
    fake_llm.reply = RuntimeError("provider down")
    with pytest.raises(LLMError, match="provider down"):
        llm_answer.answer("q", CONTEXTS, _manual())
    assert len(fake_llm.calls) == 1


def test_empty_answer_is_an_error(fake_llm):
    fake_llm.reply = ""
    with pytest.raises(LLMError, match="empty answer"):
        client.call("gemini-lite", [{"role": "user", "content": "hi"}])


def test_reasoning_model_gets_a_token_floor(fake_llm):
    client.call("chatgpt-large", [{"role": "user", "content": "hi"}], max_tokens=100)
    assert fake_llm.calls[0]["max_tokens"] >= client.REASONING_MIN_TOKENS
    assert fake_llm.calls[0]["reasoning_effort"] == client.REASONING_EFFORT


def test_missing_api_key_raises_before_any_call(no_api_key, monkeypatch):
    fake = type("Never", (), {"completion": lambda self, **kw: pytest.fail("LLM was called")})()
    monkeypatch.setattr(client, "warm_up", lambda: fake)
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY is not set"):
        client.call("gemini-lite", [{"role": "user", "content": "hi"}])


def test_unknown_model_id():
    with pytest.raises(LLMError, match="Unknown model"):
        model_router.get_model("gpt-0")


def test_models_unavailable_without_key(no_api_key):
    models = model_router.list_models()
    assert models and not any(m["available"] for m in models)
    assert all(m["why"] for m in models)


def test_route_without_any_usable_model(no_api_key):
    with pytest.raises(LLMError, match="No model is usable"):
        router.route("what is rag?", "auto")


def test_route_manual_model_without_key(no_api_key):
    with pytest.raises(LLMError, match="is not usable"):
        router.route("what is rag?", "claude-lite")


def test_rules_pick_large_model_for_complex_questions():
    available = {"gemini-lite", "claude-large"}
    assert router.route_by_rules("compare FAISS and HNSW", available)[0] == "claude-large"
    assert router.route_by_rules("what is FAISS?", available)[0] == "gemini-lite"


def test_auto_route_uses_router_model_reply(fake_llm):
    fake_llm.reply = '{"model": "claude-large", "reason": "needs reasoning"}'
    decision = router.route("why does hybrid search help?", "auto")
    assert decision["model"] == "claude-large" and decision["by"] == "llm"


def test_auto_route_falls_back_to_rules_on_bad_router_reply(fake_llm):
    fake_llm.reply = "not json"
    decision = router.route("what is FAISS?", "auto")
    assert decision["by"] == "rules" and decision["tier"] == "lite"


def test_rewrite_query_parses_json(fake_llm):
    fake_llm.reply = '{"query": "retrieval augmented generation", "changes": "expanded RAG"}'
    result = llm_answer.rewrite_query("what is rag", ["rag"])
    assert result["query"] == "retrieval augmented generation" and result["changes"] == "expanded RAG"
    assert fake_llm.calls[0]["response_format"] == {"type": "json_object"}


def test_rewrite_query_without_query_is_an_error(fake_llm):
    fake_llm.reply = "{}"
    with pytest.raises(LLMError, match="no rewritten query"):
        llm_answer.rewrite_query("what is rag")


def test_parse_json_tolerates_surrounding_text():
    assert model_router.parse_json('Sure: {"a": 1} done') == {"a": 1}
    assert model_router.parse_json("no json") == {}
