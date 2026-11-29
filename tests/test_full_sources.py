"""Real-index regression: chunks must never replace filename/full-source tools."""
from pathlib import Path
from server.main import get_document, list_documents, get_collection
from server.embeddings import tokenizer_and_limit


def test_all_original_sources_are_returned_complete():
    expected = sorted(p.name for p in Path("data/documents").glob("*.txt"))
    assert list_documents().splitlines() == expected
    for name in expected:
        original = Path("data/documents", name).read_text(encoding="utf-8")
        assert get_document(name) == f"source: {name}\n" + original
    assert get_collection("chunked").count() > len(expected)


def test_real_tokenizer_limit_metadata_and_source_caveats():
    tokenizer, limit = tokenizer_and_limit()
    stored = get_collection("chunked").get()
    for text, metadata in zip(stored["documents"], stored["metadatas"]):
        assert text.startswith("passage: ")
        assert len(tokenizer.encode(text, add_special_tokens=True)) == metadata["token_count"] <= limit
        assert Path("data/documents", metadata["source"]).is_file()
        assert metadata["section"] in text
    plant = next(text for text, meta in zip(stored["documents"], stored["metadatas"])
                 if meta["source"] == "allergens.txt" and meta["section"] == "WITHOUT ANIMAL PRODUCTS")
    assert "leave off the butter" in plant and "but not always" in plant
