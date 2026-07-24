"""Loads a directory of text files into chunks ready for indexing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text

TEXT_EXTENSIONS = {".txt", ".md"}


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    chunk_index: int


def load_documents(directory: Path, chunk_size: int = 200, overlap: int = 50) -> list[Chunk]:
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory")

    chunks: list[Chunk] = []
    # sorted: stable chunk order across platforms and runs
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(Chunk(text=chunk, source=path.name, chunk_index=i))
    return chunks
