"""Answer generation. Extractive by default (no LLM, no network); an
optional Ollama backend for a real generated answer from a local model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests

from .retrievers import RetrievedChunk


@dataclass
class Answer:
    text: str
    citations: list[str]


class Generator(ABC):
    @abstractmethod
    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> Answer: ...


class ExtractiveGenerator(Generator):
    """No LLM at all: the "answer" is the retrieved chunks themselves,
    with citations. Always available, deterministic, no network."""

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> Answer:
        if not retrieved:
            return Answer(text="No relevant passages found.", citations=[])

        parts = [f"[{r.chunk.source}] {r.chunk.text}" for r in retrieved]
        text = "\n\n".join(parts)
        # dict.fromkeys: dedupe sources, keep first-seen order
        citations = list(dict.fromkeys(r.chunk.source for r in retrieved))
        return Answer(text=text, citations=citations)


def build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
    context = "\n\n".join(f"[{r.chunk.source}] {r.chunk.text}" for r in retrieved)
    return (
        "Answer the question using only the context below. "
        "If the context doesn't contain the answer, say so.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


class OllamaGenerator(Generator):
    """Calls a local Ollama server (https://ollama.com) for a real
    generated answer. Requires Ollama running locally; no API key,
    nothing leaves the machine."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://127.0.0.1:11434",
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> Answer:
        prompt = build_prompt(question, retrieved)
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(
                f"could not reach Ollama at {self.base_url}: {e}. Is `ollama serve` running?"
            ) from e

        body = response.json()
        text = body.get("response", "").strip()
        citations = list(dict.fromkeys(r.chunk.source for r in retrieved))
        return Answer(text=text, citations=citations)
