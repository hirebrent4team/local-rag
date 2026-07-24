"""Command-line entrypoint: build an index, then ask questions against it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .corpus import load_documents
from .generators import ExtractiveGenerator, OllamaGenerator
from .pipeline import RagPipeline
from .retrievers import Bm25Retriever, TfidfRetriever

RETRIEVERS = {"tfidf": TfidfRetriever, "bm25": Bm25Retriever}


def cmd_build_index(args: argparse.Namespace) -> int:
    chunks = load_documents(Path(args.docs), chunk_size=args.chunk_size, overlap=args.overlap)
    if not chunks:
        print(f"error: no .txt or .md files found in {args.docs}", file=sys.stderr)
        return 1

    retriever_cls = RETRIEVERS[args.retriever]
    retriever = retriever_cls()
    retriever.fit(chunks)

    pipeline = RagPipeline(retriever, ExtractiveGenerator())
    pipeline.save(Path(args.index))
    print(f"indexed {len(chunks)} chunks from {args.docs} -> {args.index}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    retriever = RagPipeline.load_retriever(Path(args.index))
    generator = (
        OllamaGenerator(model=args.model) if args.generator == "ollama" else ExtractiveGenerator()
    )
    pipeline = RagPipeline(retriever, generator)

    try:
        answer = pipeline.ask(args.question, top_k=args.top_k)
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print(answer.text)
    if answer.citations:
        print(f"\nSources: {', '.join(answer.citations)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-rag")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-index", help="chunk and index a directory of documents")
    build.add_argument("docs", help="directory of .txt/.md files")
    build.add_argument("--index", default="index.joblib")
    build.add_argument("--retriever", choices=list(RETRIEVERS), default="tfidf")
    build.add_argument("--chunk-size", type=int, default=200)
    build.add_argument("--overlap", type=int, default=50)
    build.set_defaults(func=cmd_build_index)

    ask = subparsers.add_parser("ask", help="ask a question against a built index")
    ask.add_argument("question")
    ask.add_argument("--index", default="index.joblib")
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--generator", choices=["extractive", "ollama"], default="extractive")
    ask.add_argument("--model", default="llama3.2", help="ollama model name, if --generator ollama")
    ask.set_defaults(func=cmd_ask)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
