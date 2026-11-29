"""Integration fixtures build an isolated test index, never erase a user's DB."""
import os
import pytest
from pathlib import Path
from server.config import CONFIG
from server.indexer import index_documents, index_chunks


@pytest.fixture(scope="session", autouse=True)
def setup_test_database(tmp_path_factory):
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
    # Upstream's basic Chroma tests use its default ONNX embedding. Keep that
    # download task-local too, especially on small Windows system drives.
    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = Path(os.environ.get("RAG_RUNTIME_CACHE", Path.cwd() / ".cache")) / "chroma-onnx"
    old_path = CONFIG["chroma_path"]
    old_env = os.environ.get("RAG_CHROMA_PATH")
    path = tmp_path_factory.mktemp("ka-test-chroma")
    CONFIG["chroma_path"] = path
    os.environ["RAG_CHROMA_PATH"] = str(path)
    index_documents(CONFIG["documents_path"], path)
    index_chunks(CONFIG["documents_path"], path)
    yield
    CONFIG["chroma_path"] = old_path
    if old_env is None:
        os.environ.pop("RAG_CHROMA_PATH", None)
    else:
        os.environ["RAG_CHROMA_PATH"] = old_env
