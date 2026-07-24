import pytest

from local_rag.chunking import chunk_text


def test_empty_text_gives_no_chunks():
    assert chunk_text("") == []


def test_text_shorter_than_chunk_size_is_one_chunk():
    text = "one two three"
    assert chunk_text(text, chunk_size=10, overlap=2) == ["one two three"]


def test_chunks_respect_the_requested_size():
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(words, chunk_size=10, overlap=0)
    assert len(chunks) == 3
    assert chunks[0].split() == [f"w{i}" for i in range(10)]
    assert chunks[1].split() == [f"w{i}" for i in range(10, 20)]
    assert chunks[2].split() == [f"w{i}" for i in range(20, 25)]


def test_overlap_repeats_words_at_the_boundary():
    words = " ".join(f"w{i}" for i in range(15))
    chunks = chunk_text(words, chunk_size=10, overlap=3)
    # last 3 words of chunk 0 should be the first 3 of chunk 1
    assert chunks[0].split()[-3:] == chunks[1].split()[:3]


def test_rejects_zero_or_negative_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=-5)


def test_rejects_negative_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=10, overlap=-1)


def test_rejects_overlap_not_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=10, overlap=10)
