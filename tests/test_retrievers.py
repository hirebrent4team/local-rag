import pytest

from local_rag.corpus import Chunk
from local_rag.retrievers import Bm25Retriever, TfidfRetriever

RETRIEVER_CLASSES = [TfidfRetriever, Bm25Retriever]


def make_chunks():
    return [
        Chunk(
            text="rust guarantees memory safety without garbage collection",
            source="rust.txt",
            chunk_index=0,
        ),
        Chunk(
            text="postgresql is a relational database with foreign keys",
            source="db.txt",
            chunk_index=0,
        ),
    ]


@pytest.mark.parametrize("retriever_cls", RETRIEVER_CLASSES)
def test_ranks_the_relevant_document_first(retriever_cls):
    retriever = retriever_cls()
    retriever.fit(make_chunks())

    results = retriever.query("what has no garbage collector", top_k=2)

    assert len(results) >= 1
    assert results[0].chunk.source == "rust.txt"


@pytest.mark.parametrize("retriever_cls", RETRIEVER_CLASSES)
def test_an_unrelated_query_returns_nothing(retriever_cls):
    retriever = retriever_cls()
    retriever.fit(make_chunks())

    results = retriever.query("quantum telescope astrophysics", top_k=2)

    assert results == []


@pytest.mark.parametrize("retriever_cls", RETRIEVER_CLASSES)
def test_empty_corpus_returns_nothing(retriever_cls):
    retriever = retriever_cls()
    retriever.fit([])

    assert retriever.query("anything", top_k=3) == []


@pytest.mark.parametrize("retriever_cls", RETRIEVER_CLASSES)
def test_top_k_limits_the_result_count(retriever_cls):
    chunks = [
        Chunk(text=f"database topic number {i} with keywords", source=f"d{i}.txt", chunk_index=0)
        for i in range(5)
    ]
    retriever = retriever_cls()
    retriever.fit(chunks)

    results = retriever.query("database", top_k=2)
    assert len(results) <= 2


def test_bm25_does_not_go_negative_on_a_tiny_corpus():
    # regression test: BM25's raw idf formula goes negative when a term
    # appears in most/all documents, which happens constantly in small
    # corpora. BM25Plus (not BM25Okapi) fixes this; this test would fail
    # if that ever regresses back to BM25Okapi.
    chunks = [
        Chunk(
            text=(
                "relational databases store data in tables. postgresql and "
                "mysql are widely used relational databases. key value "
                "stores like redis are used as a cache in front of a "
                "database."
            ),
            source="databases.txt",
            chunk_index=0,
        )
    ]
    retriever = Bm25Retriever()
    retriever.fit(chunks)

    results = retriever.query("key value cache database", top_k=1)

    assert len(results) == 1
    assert results[0].score > 0
