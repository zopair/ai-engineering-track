"""Step 3 tests: a real BPE vocabulary learned from the sample corpus."""

from aitrack.python_core import read_text_files as read_files
from aitrack.retrieval import default_corpus_dir
from aitrack.tokenizer import BPETokenizer, compression_report, normalize, pre_tokenize


def _corpus_texts():
    return list(read_files(default_corpus_dir()).values())


def test_pre_tokenize_splits_words_and_punctuation():
    assert pre_tokenize("Firmware 3.4.1, shipped!") == ["firmware", "3", ".", "4", ".", "1", ",", "shipped", "!"]


def test_training_is_deterministic():
    texts = _corpus_texts()
    first = BPETokenizer.train(texts, num_merges=60)
    second = BPETokenizer.train(texts, num_merges=60)
    assert first.merges == second.merges
    assert first.vocab_size == 60


def test_round_trip_preserves_text():
    tokenizer = BPETokenizer.train(_corpus_texts(), num_merges=120)
    text = "the standard warranty period is 24 months from the delivery date."
    tokens = tokenizer.encode(text)
    assert tokenizer.decode(tokens) == text


def test_merges_compress_the_corpus():
    texts = _corpus_texts()
    tokenizer = BPETokenizer.train(texts, num_merges=120)
    report = compression_report(tokenizer, " ".join(texts))
    assert report["tokens"] < report["characters"]
    assert report["characters_per_token"] > 1.0


def test_rare_words_fall_back_to_characters():
    tokenizer = BPETokenizer.train(["warranty warranty warranty policy"], num_merges=10)
    tokens = tokenizer.encode("zzqx")
    assert "".join(tokens).replace("</w>", "") == normalize("zzqx").replace(" ", "")
