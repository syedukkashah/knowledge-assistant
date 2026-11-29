"""One lazy E5 instance shared by indexing and search."""
import os
from functools import lru_cache
from server.config import CONFIG

os.environ.setdefault("TQDM_DISABLE", "1")


@lru_cache(maxsize=1)
def embedding_function():
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    return SentenceTransformerEmbeddingFunction(model_name=CONFIG["embedding_model"])


def tokenizer_and_limit():
    model = embedding_function()._model
    tokenizer = model.tokenizer
    return tokenizer, min(model.max_seq_length, tokenizer.model_max_length)
