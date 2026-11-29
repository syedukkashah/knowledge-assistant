from types import SimpleNamespace as NS
import pytest
from server import main


@pytest.mark.parametrize("query,k", [("", 1), ("  ", 1), ("dog", 0), ("dog", 11), ("dog", True), ("dog", "3")])
def test_invalid_search_arguments(query, k):
    with pytest.raises(ValueError):
        main.retrieve(query, k)


def test_empty_index_and_result_count_cap(monkeypatch):
    captured = {}
    def query(**kwargs):
        captured.update(kwargs)
        return {"ids": [["faq.txt::animals::0"]], "documents": [["passage: Dogs"]],
                "metadatas": [[{"source": "faq.txt", "section": "ANIMALS"}]], "distances": [[.2]]}
    monkeypatch.setattr(main, "get_collection", lambda *args: NS(count=lambda: 0))
    with pytest.raises(ValueError, match="empty"):
        main.retrieve("dog")
    monkeypatch.setattr(main, "get_collection", lambda *args: NS(count=lambda: 1, query=query))
    hits = main.retrieve("dog", 10)
    assert captured["n_results"] == 1 and captured["query_texts"] == ["query: dog"]
    assert hits[0]["text"] == "Dogs" and hits[0]["metadata"]["section"] == "ANIMALS"


def test_full_source_lookup_uses_baseline_even_when_chunk_mode(monkeypatch):
    modes = []
    def collection(mode):
        modes.append(mode)
        return NS(get=lambda **kwargs: {"ids": ["faq.txt"], "documents": ["passage: complete original text"]})
    monkeypatch.setattr(main, "get_collection", collection)
    assert main.list_documents() == "faq.txt"
    assert main.get_document("faq.txt").endswith("complete original text")
    assert modes == ["baseline", "baseline"]
