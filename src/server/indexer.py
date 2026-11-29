"""Upstream whole-file E5 baseline plus independent titled-section indexing."""
import os
from pathlib import Path
import chromadb
from server.config import CONFIG
from server.embeddings import embedding_function, tokenizer_and_limit
from server.chunking import chunk_document

os.environ.setdefault("TQDM_DISABLE", "1")
E5_DOCUMENT_PREFIX = "passage: "


def load_text_files(documents_path: Path) -> list[dict]:
    files = []
    for txt_file in sorted(documents_path.glob("*.txt")):
        content = txt_file.read_text(encoding="utf-8")
        files.append({"filename": txt_file.name, "content": content})
        print(f"  read: {txt_file.name} ({len(content)} chars)")
    return files


def index_documents(documents_path: Path, chroma_path: Path,
                    collection_name: str = "documents") -> int:
    """Keep one complete stored item per file, as in the prescribed starter.

    E5 embeds a model-limited input, but Chroma retains the complete original
    stored text for exact document tools. Explicit close avoids Windows locks.
    """
    files = load_text_files(documents_path)
    if not files:
        print("Warning: no text files found")
        return 0
    with chromadb.PersistentClient(path=str(chroma_path)) as client:
        if collection_name in [c.name for c in client.list_collections()]:
            client.delete_collection(collection_name)
        collection = client.create_collection(collection_name, embedding_function=embedding_function())
        collection.add(ids=[f["filename"] for f in files],
                       documents=[E5_DOCUMENT_PREFIX + f["content"] for f in files],
                       metadatas=[{"source": f["filename"]} for f in files])
    print(f"Indexed {len(files)} original full-file sources")
    return len(files)


def index_chunks(documents_path: Path, chroma_path: Path) -> int:
    """Rebuild only document_chunks, preserving the full-file baseline."""
    tokenizer, limit = tokenizer_and_limit()
    chunks = [chunk for source in load_text_files(documents_path)
              for chunk in chunk_document(source["filename"], source["content"], tokenizer, limit)]
    with chromadb.PersistentClient(path=str(chroma_path)) as client:
        if "document_chunks" in [c.name for c in client.list_collections()]:
            client.delete_collection("document_chunks")
        collection = client.create_collection("document_chunks", embedding_function=embedding_function())
        if chunks:
            collection.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
                           metadatas=[c["metadata"] for c in chunks])
    print(f"Indexed {len(chunks)} titled chunks; actual E5 limit={limit} tokens")
    return len(chunks)


def main():
    index_documents(CONFIG["documents_path"], CONFIG["chroma_path"])
    index_chunks(CONFIG["documents_path"], CONFIG["chroma_path"])


if __name__ == "__main__":
    main()
