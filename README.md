# local-rag

A retrieval-augmented generation pipeline. Chunking, retrieval, and an
extractive answer all run locally with no API key and no model
download required. An optional Ollama backend gives a real generated
answer from a local LLM, still with nothing leaving the machine.

## Running it

```
python -m venv venv
./venv/bin/pip install -e ".[dev]"

./venv/bin/local-rag build-index examples/docs --index index.joblib
./venv/bin/local-rag ask "what language has no garbage collector" --index index.joblib
```

`examples/docs/` has a few short files on programming languages,
databases, and networking, enough to try retrieval against something
real without needing your own corpus first.

## Retrievers

Two backends, both local, picked with `--retriever` at index time:

- `tfidf` (default): cosine similarity over TF-IDF vectors. Works
  immediately, nothing to download.
- `bm25`: BM25Plus over tokenized text. Tends to do better on
  keyword-heavy queries. Uses BM25Plus specifically, not the more
  common BM25Okapi: the standard Okapi IDF formula goes negative for
  terms that appear in most or all documents, which happens constantly
  in a small corpus, and would silently drop good matches. See
  test_bm25_does_not_go_negative_on_a_tiny_corpus for the regression
  test that caught this during development.

## Generators

- `extractive` (default): no LLM at all. The answer is the retrieved
  chunks themselves with citations. Deterministic, no network.
- `ollama`: sends the retrieved context and question to a local
  [Ollama](https://ollama.com) server (`http://127.0.0.1:11434` by
  default) and returns the generated response. Requires `ollama serve`
  running locally; fails with a clear error if it isn't, rather than a
  raw connection traceback.

```
./venv/bin/local-rag ask "what has no garbage collector" --index index.joblib --generator ollama --model llama3.2
```

## Tests

```
pytest -v
ruff check .
ruff format --check .
```

Tests are written to be falsifiable, not tautological. The retriever
tests assert that a query actually ranks the relevant document first
and that an unrelated query returns nothing, not just that `query()`
returns a list. The Ollama generator's tests mock the HTTP call so
they never touch the network, but still assert on the real request
body sent and the real response parsed. The BM25 test above exists
specifically because the first implementation had a real bug: it used
BM25Okapi and a naive `.split()` tokenizer, and a keyword match that
should have scored positively was silently dropped.
