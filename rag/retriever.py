"""FAISS-based retrieval for the local AutoStream knowledge base."""

import hashlib
import math
import re
from functools import lru_cache
from typing import Iterable, List

from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

from rag.loader import load_documents


class LocalKeywordEmbeddings(Embeddings):
    """Small deterministic embedding fallback for local development."""

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9]+", text.lower())

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            index = int(digest, 16) % self.dimensions
            vector[index] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]

        return vector

    def embed_documents(self, texts: Iterable[str]) -> List[List[float]]:
        """Embed a list of documents."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embed a query."""
        return self._embed(text)


def create_vector_store(documents):
    """Create a FAISS vector store from LangChain documents."""
    return FAISS.from_documents(documents, LocalKeywordEmbeddings())


def get_retriever(vector_store):
    """Create a similarity-search retriever."""
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})


@lru_cache(maxsize=1)
def _cached_vector_store():
    documents = load_documents()
    if not documents:
        return None
    return create_vector_store(documents)


def retrieve_context(query: str) -> str:
    """Retrieve the top relevant knowledge chunks for a user query."""
    vector_store = _cached_vector_store()
    if vector_store is None:
        return ""

    retriever = get_retriever(vector_store)

    if hasattr(retriever, "invoke"):
        results = retriever.invoke(query)
    else:
        results = retriever.get_relevant_documents(query)

    if not results:
        return ""

    return "\n\n".join(document.page_content for document in results[:3])
