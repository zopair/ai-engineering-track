"""Step 4 tests: the LLM seam and the deterministic offline backend."""

import pytest

from aitrack.llm import (
    NO_ANSWER,
    ExtractiveLLM,
    HTTPChatLLM,
    LLMNotConfigured,
    TemplateLLM,
    get_llm,
)
from aitrack.rag import build_prompt
from aitrack.retrieval import Hit


def _hits():
    return [
        Hit(doc_id="02_warranty_policy", title="Warranty policy", index=0, score=3.1,
            text="The standard warranty period is 24 months from the delivery date for the Atlas AH-100."),
        Hit(doc_id="07_shipping_returns", title="Shipping and returns", index=0, score=1.4,
            text="Delivery inside Egypt takes 3 to 5 business days."),
    ]


def test_offline_answer_is_deterministic_and_cited():
    llm = ExtractiveLLM()
    prompt = build_prompt("What is the standard warranty period?", _hits())
    first = llm.complete(prompt)
    second = llm.complete(prompt)
    assert first.text == second.text
    assert "24 months" in first.text
    assert "[1]" in first.text
    assert first.deterministic is True


def test_offline_answer_ignores_the_source_label():
    llm = ExtractiveLLM()
    prompt = build_prompt("What is the standard warranty period?", _hits())
    assert "02_warranty_policy" not in llm.complete(prompt).text


def test_offline_abstains_without_overlap():
    llm = ExtractiveLLM()
    prompt = build_prompt("What is the CEO's shoe size?", _hits())
    assert llm.complete(prompt).text == NO_ANSWER


def test_template_backend_returns_fixed_text():
    assert TemplateLLM("fixed [1]").complete("anything").text == "fixed [1]"


def test_get_llm_defaults_to_offline(monkeypatch):
    monkeypatch.delenv("AITRACK_LLM_MODE", raising=False)
    assert get_llm().mode == "offline"


def test_http_mode_without_settings_fails_loudly(monkeypatch):
    monkeypatch.setenv("AITRACK_LLM_MODE", "http")
    monkeypatch.delenv("AITRACK_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("AITRACK_LLM_API_KEY", raising=False)
    monkeypatch.delenv("AITRACK_LLM_MODEL", raising=False)
    with pytest.raises(LLMNotConfigured):
        get_llm()


def test_unknown_mode_fails_loudly(monkeypatch):
    monkeypatch.setenv("AITRACK_LLM_MODE", "gpt-magic")
    with pytest.raises(LLMNotConfigured):
        get_llm()


def test_http_client_requires_configuration():
    with pytest.raises(TypeError):
        HTTPChatLLM()  # type: ignore[call-arg]
