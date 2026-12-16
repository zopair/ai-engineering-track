"""Step 1 tests: the language constructs the rest of the repo leans on."""

import json

import pytest

from aitrack.python_core import (
    AITrackError,
    CorpusError,
    Document,
    LogLevel,
    Timer,
    chunked,
    log_line,
    read_text_files,
    retry,
    safe_div,
    sliding_window,
)


def test_document_is_immutable_and_hashable():
    doc = Document("d1", "Title", "some text here")
    with pytest.raises(Exception):
        doc.title = "other"  # frozen dataclass
    assert {doc, doc} == {doc}
    assert doc.words == 3


def test_document_with_tag_returns_copy():
    doc = Document("d1", "Title", "text")
    tagged = doc.with_tag("policy")
    assert tagged.tags == ("policy",)
    assert doc.tags == ()
    assert tagged.with_tag("policy") is tagged


def test_timer_records_elapsed_time():
    with Timer("work") as timer:
        sum(range(1000))
    assert timer.elapsed_ms >= 0
    assert "work" in str(timer)


def test_chunked_is_lazy_and_keeps_remainder():
    assert list(chunked(range(5), 2)) == [[0, 1], [2, 3], [4]]
    with pytest.raises(ValueError):
        list(chunked(range(3), 0))


def test_sliding_window_overlaps():
    assert list(sliding_window([1, 2, 3, 4], 3)) == [(1, 2, 3), (2, 3, 4)]
    assert list(sliding_window([1, 2], 3)) == []


def test_retry_retries_then_succeeds_and_keeps_name():
    calls = {"n": 0}

    @retry(attempts=3, exceptions=(ValueError,))
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("not yet")
        return "done"

    assert flaky() == "done"
    assert calls["n"] == 3
    assert flaky.__name__ == "flaky"


def test_retry_raises_the_last_error():
    @retry(attempts=2, exceptions=(KeyError,))
    def always_fails():
        raise KeyError("nope")

    with pytest.raises(KeyError):
        always_fails()


def test_read_text_files_raises_typed_error():
    with pytest.raises(CorpusError):
        read_text_files("/definitely/not/here")
    assert issubclass(CorpusError, AITrackError)


def test_read_text_files_reads_corpus():
    from aitrack.retrieval import default_corpus_dir

    files = read_text_files(default_corpus_dir())
    assert "02_warranty_policy" in files
    assert "24 months" in files["02_warranty_policy"]


def test_log_line_is_stable_and_sorted():
    line = log_line(LogLevel.INFO, "retrieved", docs=3, ms=1.5)
    assert line == "INFO    retrieved | docs=3 ms=1.5"


def test_safe_div():
    assert safe_div(10, 2) == 5
    assert safe_div(1, 0) == 0.0
    assert safe_div(1, 0, default=-1) == -1


def test_json_round_trip_of_dataclass_asdict():
    doc = Document("d1", "T", "text", ("a",))
    payload = json.dumps({"doc_id": doc.doc_id, "tags": list(doc.tags)})
    assert json.loads(payload)["tags"] == ["a"]
