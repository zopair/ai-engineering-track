"""Step 6 tests: chunking, BM25, TF-IDF and the corpus loader."""

import pytest

from aitrack.retrieval import (
    BM25Index,
    TfidfIndex,
    build_index,
    content_terms,
    default_corpus_dir,
    load_corpus,
    split_document,
    tokenize,
)


def test_corpus_loads_eight_documents_and_skips_readme(chunks):
    doc_ids = sorted({chunk.doc_id for chunk in chunks})
    assert "readme" not in doc_ids
    assert len(doc_ids) == 8
    assert "02_warranty_policy" in doc_ids


def test_heading_marker_is_stripped_from_chunk_text(chunks):
    for chunk in chunks:
        assert "#" not in chunk.text


def test_split_document_overlaps_and_keeps_every_word():
    text = " ".join(f"w{i}" for i in range(30))
    pieces = split_document(text, max_words=10, overlap=4)
    assert len(pieces) > 1
    assert pieces[0].split()[:10] == [f"w{i}" for i in range(10)]
    assert pieces[1].split()[:4] == [f"w{i}" for i in range(6, 10)]
    assert "w29" in pieces[-1]


def test_short_document_is_one_chunk():
    assert split_document("just a few words", max_words=70) == ["just a few words"]


def test_tokenize_keeps_version_numbers():
    assert "3.4.1" in tokenize("Firmware 3.4.1 shipped")


def test_content_terms_drop_stopwords():
    assert content_terms("What is the warranty period?") == ["warranty", "period"]


def test_bm25_ranks_the_warranty_document_first(index):
    hits = index.search("standard warranty period", k=3)
    assert hits[0].doc_id == "02_warranty_policy"
    assert hits[0].score > hits[1].score


def test_bm25_scores_are_positive_and_ordered(index):
    scores = [hit.score for hit in index.search("firmware update", k=4)]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_bm25_returns_nothing_for_unrelated_text(index):
    assert index.search("zebra quantum harmonica") == []


def test_idf_falls_as_a_term_gets_common(index):
    assert index.idf("warranty") < index.idf("reseller")


def test_tfidf_finds_the_warranty_document(tfidf):
    hits = tfidf.search("standard warranty period", k=3)
    assert "02_warranty_policy" in [hit.doc_id for hit in hits]
    assert all(0 < hit.score <= 1.000001 for hit in hits)


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        BM25Index([])
    with pytest.raises(ValueError):
        TfidfIndex([])


def test_build_index_rejects_unknown_kind(chunks):
    with pytest.raises(ValueError):
        build_index("vector-db", chunks)


def test_missing_corpus_directory_is_reported():
    with pytest.raises(FileNotFoundError):
        load_corpus(default_corpus_dir() / "nope")
