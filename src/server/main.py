"""MCP discovery/invocation over clean stdio; Chroma implements retrieval."""
import os
import sys
from typing import Annotated
import chromadb
from pydantic import Field
from mcp.server.mcpserver import MCPServer
from server.config import CONFIG
from server.embeddings import embedding_function

mcp = MCPServer("rag-search-server")
_collections = {}


def debug_log(message):
    if os.environ.get("RAG_DEBUG") == "1":
        print(message, file=sys.stderr)


def get_collection(mode=None):
    mode = mode or CONFIG["retrieval_mode"]
    if mode not in ("baseline", "chunked"):
        raise ValueError("RAG_RETRIEVAL_MODE must be baseline or chunked")
    name = "documents" if mode == "baseline" else "document_chunks"
    if name not in _collections:
        client = chromadb.PersistentClient(path=str(CONFIG["chroma_path"]))
        _collections[name] = client.get_collection(name, embedding_function=embedding_function())
    return _collections[name]


def retrieve(query, top_k=5, mode=None):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("top_k must be an integer from 1 to 10")
    collection = get_collection(mode)
    count = collection.count()
    if not count:
        raise ValueError("Index is empty; run python -m server.indexer")
    result = collection.query(query_texts=["query: " + query.strip()], n_results=min(top_k, count))
    return [{"id": identifier, "text": text.removeprefix("passage: "),
             "metadata": metadata, "distance": distance}
            for identifier, text, metadata, distance in zip(result["ids"][0], result["documents"][0],
                                                           result["metadatas"][0], result["distances"][0])]


@mcp.tool()
def search(query: Annotated[str, Field(min_length=1)],
           top_k: Annotated[int, Field(ge=1, le=10, strict=True)] = 5) -> str:
    """Search The Wandering Kettle cafe documents by meaning.

    Ask a focused query about menu, prices, hours, access, animals, work,
    allergies, staff or history. top_k is 1..10 (default 5). Results are
    nearest passages, not proof the requested fact exists. Use get_document
    for a complete source when adjacent conditions may matter.
    """
    hits = retrieve(query, top_k)
    return "\n\n".join(f"[{i}] source: {h['metadata']['source']}; "
                       f"section: {h['metadata'].get('section', 'whole file')}; "
                       f"id: {h['id']}; distance: {h['distance']:.6f}\n{h['text']}"
                       for i, h in enumerate(hits, 1))


@mcp.tool()
def list_documents() -> str:
    """List available source filenames, one per line; use before fetching an unknown filename."""
    return "\n".join(sorted(get_collection("baseline").get()["ids"]))


@mcp.tool()
def get_document(name: Annotated[str, Field(min_length=1)]) -> str:
    """Return a complete cafe source by exact filename from list_documents or search.

    Useful for full menu choices or complete allergy conditions. Never pass a chunk ID.
    """
    result = get_collection("baseline").get(ids=[name])
    if not result["documents"]:
        raise ValueError(f"There is no document named {name}; call list_documents")
    return f"source: {name}\n" + result["documents"][0].removeprefix("passage: ")


if __name__ == "__main__":
    mcp.run()
