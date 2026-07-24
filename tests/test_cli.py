import argparse
from unittest.mock import patch

import pytest
import requests

from local_rag.cli import build_parser, cmd_ask, cmd_build_index


def write_docs(tmp_path):
    (tmp_path / "rust.txt").write_text("rust is a systems language with no garbage collector. " * 3)
    return tmp_path


def test_parser_requires_a_subcommand():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_build_index_then_ask_end_to_end(tmp_path, capsys):
    write_docs(tmp_path)
    index_path = tmp_path / "index.joblib"

    build_args = argparse.Namespace(
        docs=str(tmp_path), index=str(index_path), retriever="tfidf", chunk_size=200, overlap=50
    )
    assert cmd_build_index(build_args) == 0
    assert index_path.is_file()
    capsys.readouterr()

    ask_args = argparse.Namespace(
        question="what has no garbage collector",
        index=str(index_path),
        top_k=3,
        generator="extractive",
        model="llama3.2",
    )
    assert cmd_ask(ask_args) == 0
    out = capsys.readouterr().out
    assert "rust.txt" in out


def test_build_index_on_an_empty_directory_errors(tmp_path, capsys):
    args = argparse.Namespace(
        docs=str(tmp_path),
        index=str(tmp_path / "index.joblib"),
        retriever="tfidf",
        chunk_size=200,
        overlap=50,
    )
    exit_code = cmd_build_index(args)
    assert exit_code == 1
    assert "no .txt or .md files" in capsys.readouterr().err


def test_ask_with_ollama_generator_and_no_server_running_errors_cleanly(tmp_path, capsys):
    write_docs(tmp_path)
    index_path = tmp_path / "index.joblib"
    cmd_build_index(
        argparse.Namespace(
            docs=str(tmp_path),
            index=str(index_path),
            retriever="tfidf",
            chunk_size=200,
            overlap=50,
        )
    )
    capsys.readouterr()

    ask_args = argparse.Namespace(
        question="what has no gc",
        index=str(index_path),
        top_k=3,
        generator="ollama",
        model="llama3.2",
    )
    with patch(
        "local_rag.generators.requests.post",
        side_effect=requests.ConnectionError("refused"),
    ):
        exit_code = cmd_ask(ask_args)

    assert exit_code == 1
    assert "ollama serve" in capsys.readouterr().err
