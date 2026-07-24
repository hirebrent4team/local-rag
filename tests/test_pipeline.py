from local_rag.pipeline import RagPipeline
from local_rag.retrievers import TfidfRetriever


def write_docs(tmp_path):
    (tmp_path / "rust.txt").write_text(
        "rust is a systems language with no garbage collector, using "
        "ownership and borrowing checked at compile time. " * 3
    )
    (tmp_path / "db.txt").write_text(
        "postgresql is a relational database with foreign keys and transactions. " * 3
    )
    return tmp_path


class TestFromDirectory:
    def test_answers_from_the_relevant_document(self, tmp_path):
        write_docs(tmp_path)
        pipeline = RagPipeline.from_directory(tmp_path)

        answer = pipeline.ask("what language has no garbage collector")

        assert "rust.txt" in answer.citations
        assert "db.txt" not in answer.citations

    def test_ask_forwards_top_k_to_the_retriever(self, tmp_path):
        write_docs(tmp_path)
        pipeline = RagPipeline.from_directory(tmp_path, retriever=TfidfRetriever())

        answer = pipeline.ask("database or rust", top_k=1)

        assert len(answer.citations) <= 1


class TestSaveAndLoad:
    def test_a_loaded_retriever_answers_the_same_as_before_saving(self, tmp_path):
        write_docs(tmp_path)
        pipeline = RagPipeline.from_directory(tmp_path)

        index_path = tmp_path / "index.joblib"
        pipeline.save(index_path)

        loaded_retriever = RagPipeline.load_retriever(index_path)
        reloaded = RagPipeline(loaded_retriever, pipeline.generator)

        original = pipeline.ask("what has no garbage collector")
        after_reload = reloaded.ask("what has no garbage collector")
        assert original.citations == after_reload.citations

    def test_save_creates_parent_directories(self, tmp_path):
        write_docs(tmp_path)
        pipeline = RagPipeline.from_directory(tmp_path)

        nested = tmp_path / "nested" / "dir" / "index.joblib"
        pipeline.save(nested)

        assert nested.is_file()
