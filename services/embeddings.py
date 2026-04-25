"""Embedding providers for vector search."""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer


class BaseEmbedder(ABC):
    """Abstract embedding interface."""

    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts."""

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single query."""

        return self.embed_texts([text])[0]


class LocalHashingEmbedder(BaseEmbedder):
    """Deterministic local embedding fallback for offline development."""

    def __init__(self, dimension: int = 1536) -> None:
        """Create a local hashing embedder."""

        self.dimension = dimension
        self.vectorizer = HashingVectorizer(n_features=dimension, alternate_sign=False, norm="l2")

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts into normalized hashing vectors."""

        matrix = self.vectorizer.transform(texts)
        return matrix.astype("float32").toarray()


def build_embedder(dimension: int = 1536) -> BaseEmbedder:
    """Create the local embedding provider."""

    return LocalHashingEmbedder(dimension=dimension)
