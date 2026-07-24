"""Wires a retriever and a generator into a single ask(question) call."""

from __future__ import annotations

from pathlib import Path

import joblib

from .corpus import Chunk, load_documents
from .generators import Answer, ExtractiveGenerator, Generator
from .retrievers import Retriever, TfidfRetriever


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        retriever: Retriever | None = None,
        generator: Generator | None = None,
        chunk_size: int = 200,
        overlap: int = 50,
    ) -> RagPipeline:
        chunks = load_documents(directory, chunk_size=chunk_size, overlap=overlap)
        return cls.from_chunks(chunks, retriever=retriever, generator=generator)

    @classmethod
    def from_chunks(
        cls,
        chunks: list[Chunk],
        retriever: Retriever | None = None,
        generator: Generator | None = None,
    ) -> RagPipeline:
        retriever = retriever or TfidfRetriever()
        generator = generator or ExtractiveGenerator()
        retriever.fit(chunks)
        return cls(retriever, generator)

    def ask(self, question: str, top_k: int = 3) -> Answer:
        retrieved = self.retriever.query(question, top_k=top_k)
        return self.generator.generate(question, retrieved)

    def save(self, path: Path) -> None:
        # only ever loads a file this same process wrote, see load()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.retriever, path)

    @classmethod
    def load_retriever(cls, path: Path) -> Retriever:
        # joblib is pickle-based: only load an index file you built
        # yourself with save() above, never one from an untrusted source.
        return joblib.load(path)
