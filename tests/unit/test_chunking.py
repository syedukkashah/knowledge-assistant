from pathlib import Path
from server.chunking import chunk_document


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.split()) + [0, 0]


def test_real_allergy_sections_keep_conditions_and_stable_metadata():
    text = Path("data/documents/allergens.txt").read_text(encoding="utf-8")
    chunks = chunk_document("allergens.txt", text, Tokenizer(), 512)
    assert chunks == chunk_document("allergens.txt", text, Tokenizer(), 512)
    plant = next(c for c in chunks if c["metadata"]["section"] == "WITHOUT ANIMAL PRODUCTS")
    assert "leave off the butter" in plant["text"] and "but not always" in plant["text"]
    nuts = next(c for c in chunks if c["metadata"]["section"] == "NUTS")
    assert "same" in nuts["text"] and "free of traces" in nuts["text"]
    assert all(c["metadata"]["source"] == "allergens.txt" for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_large_section_splits_without_exceeding_prefix_title_budget():
    text = "Title\n\nSECTION\n\n" + " ".join(f"Sentence number {i} ends here." for i in range(100))
    chunks = chunk_document("long.txt", text, Tokenizer(), 40)
    assert len(chunks) > 1
    assert all(len(Tokenizer().encode(c["text"])) <= 40 for c in chunks)
    for i in range(100):
        assert any(f"number {i} ends here." in c["text"] for c in chunks)


def test_headingless_and_empty_documents():
    assert chunk_document("empty.txt", "", Tokenizer(), 100) == []
    chunks = chunk_document("note.txt", "One short note.", Tokenizer(), 100)
    assert "One short note." in chunks[0]["text"]


def test_long_headingless_first_paragraph_is_content_not_an_oversized_title():
    text = " ".join(f"Original sentence {i}." for i in range(100))
    chunks = chunk_document("plain.txt", text, Tokenizer(), 30)
    assert all(c["metadata"]["title"] == "plain.txt" for c in chunks)
    assert all(len(Tokenizer().encode(c["text"])) <= 30 for c in chunks)
    assert all(any(f"Original sentence {i}." in c["text"] for c in chunks) for i in range(100))
