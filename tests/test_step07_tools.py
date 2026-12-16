"""Step 7 tests: the tool registry and every tool behind it."""

import pytest

from aitrack.agent_tools import build_default_registry, calculator, convert_units, text_stats


@pytest.fixture(scope="module")
def registry():
    return build_default_registry()


def test_registry_exposes_contracts(registry):
    assert registry.names() == ["calculator", "convert_units", "read_document", "search_corpus", "text_stats", "today"]
    contract = next(c for c in registry.contracts() if c["name"] == "search_corpus")
    assert contract["required"] == ["query"]
    assert contract["parameters"] == {"query": "str", "k": "int"}


def test_unknown_tool_returns_an_error_not_an_exception(registry):
    result = registry.call("delete_everything", {})
    assert result.ok is False
    assert "unknown tool" in result.error


def test_missing_argument_is_rejected(registry):
    result = registry.call("calculator", {})
    assert result.ok is False
    assert "missing required arguments" in result.error


def test_unexpected_argument_is_rejected(registry):
    result = registry.call("calculator", {"expression": "1+1", "sudo": True})
    assert result.ok is False
    assert "unexpected arguments" in result.error


def test_integer_argument_is_coerced(registry):
    result = registry.call("search_corpus", {"query": "warranty", "k": "2"})
    assert result.ok is True
    assert len(result.value["hits"]) <= 2


def test_bad_integer_argument_is_rejected(registry):
    result = registry.call("search_corpus", {"query": "warranty", "k": "two"})
    assert result.ok is False
    assert "must be int" in result.error


def test_calculator_evaluates_arithmetic(registry):
    assert registry.call("calculator", {"expression": "17*23+5"}).value["value"] == 396
    assert calculator("(2+3)**2")["value"] == 25
    assert calculator("-4/2")["value"] == -2


def test_calculator_rejects_code_execution(registry):
    for expression in ["__import__('os').system('ls')", "open('/etc/passwd')", "abs(-1)", "[1,2,3]"]:
        result = registry.call("calculator", {"expression": expression})
        assert result.ok is False, expression


def test_calculator_rejects_division_by_zero_and_huge_powers():
    with pytest.raises(Exception):
        calculator("1/0")
    with pytest.raises(Exception):
        calculator("2**999")


def test_text_stats_counts():
    stats = text_stats("The hub ships from Cairo. It has two models!")
    assert stats["words"] == 9
    assert stats["sentences"] == 2
    assert stats["characters"] == len("The hub ships from Cairo. It has two models!")


def test_convert_units_length_mass_temperature():
    assert convert_units(10, "km", "mi")["value"] == 6.2137
    assert convert_units(1, "kg", "lb")["value"] == 2.2046
    assert convert_units(100, "c", "f")["value"] == 212.0


def test_convert_units_rejects_unknown_units():
    with pytest.raises(Exception):
        convert_units(1, "kg", "km")


def test_read_document_returns_the_document(registry):
    result = registry.call("read_document", {"doc_id": "02_warranty_policy"})
    assert result.ok is True
    assert "24 months" in result.value["observation"]


def test_read_document_cannot_escape_the_corpus(registry):
    for doc_id in ["../etc/passwd", "/etc/passwd", "01_product_overview.md"]:
        result = registry.call("read_document", {"doc_id": doc_id})
        assert result.ok is False
        assert "unknown document" in result.error


def test_search_corpus_returns_hits_and_an_observation(registry):
    result = registry.call("search_corpus", {"query": "standard warranty period"})
    assert result.ok is True
    assert result.value["top_doc"] == "02_warranty_policy"
    assert "24 months" in result.value["observation"]


def test_search_corpus_handles_no_matches(registry):
    result = registry.call("search_corpus", {"query": "zebra harmonica"})
    assert result.ok is True
    assert result.value["hits"] == []


def test_today_returns_an_iso_date(registry):
    result = registry.call("today", {})
    assert result.ok is True
    assert len(result.value["date"]) == 10
    assert result.value["date"][4] == "-"
