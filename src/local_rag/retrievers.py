"""Retrieval backends. Both run locally, no model download or API key."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .corpus import Chunk

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    # strips punctuation: "database." and "database" must match
    return _WORD_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever(ABC):
    @abstractmethod
    def fit(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def query(self, question: str, top_k: int = 3) -> list[RetrievedChunk]: ...


class TfidfRetriever(Retriever):
    """Cosine similarity over TF-IDF vectors. The default backend: no
    model to download, works the instant you install the package."""

    def __init__(self) -> None:
        self._vectorizer = TfidfVectorizer()
        self._matrix = None
        self._chunks: list[Chunk] = []

    def fit(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        if not chunks:
            self._matrix = None
            return
        self._matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    def query(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        if self._matrix is None or not self._chunks:
            return []
        query_vec = self._vectorizer.transform([question])
        scores = cosine_similarity(query_vec, self._matrix)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


class Bm25Retriever(Retriever):
    """BM25 over lowercased, punctuation-stripped tokens. A lexical
    alternative to TF-IDF, better with keyword-heavy queries."""

    def __init__(self) -> None:
        self._bm25: BM25Plus | None = None
        self._chunks: list[Chunk] = []

    def fit(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        if not chunks:
            self._bm25 = None
            return
        tokenized = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Plus(tokenized)

    def query(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(question))
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]
