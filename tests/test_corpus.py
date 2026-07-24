import pytest

from local_rag.corpus import load_documents


def test_loads_txt_and_md_but_not_other_extensions(tmp_path):
    (tmp_path / "a.txt").write_text("hello world " * 5)
    (tmp_path / "b.md").write_text("markdown content here " * 5)
    (tmp_path / "c.json").write_text('{"ignored": true}')

    chunks = load_documents(tmp_path, chunk_size=100, overlap=0)
    sources = {c.source for c in chunks}
    assert sources == {"a.txt", "b.md"}


def test_chunk_index_is_per_source_starting_at_zero(tmp_path):
    words = " ".join(f"w{i}" for i in range(25))
    (tmp_path / "doc.txt").write_text(words)

    chunks = load_documents(tmp_path, chunk_size=10, overlap=0)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_empty_directory_gives_no_chunks(tmp_path):
    assert load_documents(tmp_path) == []


def test_raises_on_a_path_that_is_not_a_directory(tmp_path):
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hello")
    with pytest.raises(NotADirectoryError):
        load_documents(file_path)


def test_order_is_stable_and_alphabetical(tmp_path):
    (tmp_path / "z.txt").write_text("z content " * 5)
    (tmp_path / "a.txt").write_text("a content " * 5)

    chunks = load_documents(tmp_path, chunk_size=100, overlap=0)
    assert [c.source for c in chunks] == ["a.txt", "z.txt"]
