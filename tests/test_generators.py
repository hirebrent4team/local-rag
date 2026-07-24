from unittest.mock import Mock, patch

import pytest
import requests

from local_rag.corpus import Chunk
from local_rag.generators import ExtractiveGenerator, OllamaGenerator
from local_rag.retrievers import RetrievedChunk


def make_retrieved():
    return [
        RetrievedChunk(
            chunk=Chunk(text="rust has no garbage collector", source="rust.txt", chunk_index=0),
            score=0.9,
        )
    ]


class TestExtractiveGenerator:
    def test_no_results_gives_a_clear_no_answer(self):
        answer = ExtractiveGenerator().generate("anything", [])
        assert answer.citations == []
        assert "no relevant" in answer.text.lower()

    def test_includes_the_source_and_text_of_each_chunk(self):
        answer = ExtractiveGenerator().generate("does rust have a gc", make_retrieved())
        assert "rust.txt" in answer.text
        assert "rust has no garbage collector" in answer.text
        assert answer.citations == ["rust.txt"]

    def test_citations_deduplicate_but_keep_first_seen_order(self):
        retrieved = [
            RetrievedChunk(chunk=Chunk(text="a", source="x.txt", chunk_index=0), score=1.0),
            RetrievedChunk(chunk=Chunk(text="b", source="y.txt", chunk_index=0), score=0.9),
            RetrievedChunk(chunk=Chunk(text="c", source="x.txt", chunk_index=1), score=0.8),
        ]
        answer = ExtractiveGenerator().generate("q", retrieved)
        assert answer.citations == ["x.txt", "y.txt"]


class TestOllamaGenerator:
    def test_posts_the_built_prompt_and_returns_the_response_text(self):
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {"response": "  rust has no gc  "}

        with patch("local_rag.generators.requests.post", return_value=mock_response) as mock_post:
            answer = OllamaGenerator(model="llama3.2").generate(
                "does rust have a gc", make_retrieved()
            )

        assert answer.text == "rust has no gc"
        assert answer.citations == ["rust.txt"]

        call_kwargs = mock_post.call_args.kwargs
        assert call_kwargs["json"]["model"] == "llama3.2"
        assert "rust has no garbage collector" in call_kwargs["json"]["prompt"]
        assert call_kwargs["json"]["stream"] is False

    def test_a_connection_failure_raises_a_clear_error(self):
        with patch(
            "local_rag.generators.requests.post",
            side_effect=requests.ConnectionError("refused"),
        ):
            with pytest.raises(RuntimeError, match="ollama serve"):
                OllamaGenerator().generate("q", make_retrieved())

    def test_uses_the_configured_base_url(self):
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {"response": "ok"}

        with patch("local_rag.generators.requests.post", return_value=mock_response) as mock_post:
            OllamaGenerator(base_url="http://127.0.0.1:9999").generate("q", [])

        called_url = mock_post.call_args.args[0]
        assert called_url == "http://127.0.0.1:9999/api/generate"
