"""FAISS vector index with metadata persistence."""

from dataclasses import asdict
from pathlib import Path
import json

import faiss
import numpy as np

from services.chunking import TextChunk


class FAISSVectorStore:
    """Local FAISS index for chunk retrieval."""

    def __init__(self, dimension: int) -> None:
        """Initialize an inner-product index for normalized embeddings."""

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[TextChunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[TextChunk]) -> None:
        """Add embeddings and their chunk metadata to the index."""

        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Expected dimension {self.dimension}, got {embeddings.shape[1]}")
        self.index.add(embeddings.astype("float32"))
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[tuple[TextChunk, float]]:
        """Search the index and return matching chunks with similarity scores."""

        if self.index.ntotal == 0:
            return []
        query = np.array([query_embedding], dtype="float32")
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))
        results: list[tuple[TextChunk, float]] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            results.append((self.chunks[int(index)], float(score)))
        return results

    def save(self, folder_path: Path) -> None:
        """Persist the FAISS index and chunk metadata."""

        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        payload = [asdict(chunk) for chunk in self.chunks]
        (folder / "metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder_path: Path, dimension: int) -> "FAISSVectorStore":
        """Load a persisted FAISS index and chunk metadata."""

        folder = Path(folder_path)
        store = cls(dimension=dimension)
        index_path = folder / "index.faiss"
        metadata_path = folder / "metadata.json"
        if not index_path.exists() or not metadata_path.exists():
            return store
        store.index = faiss.read_index(str(index_path))
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        store.chunks = [TextChunk(**item) for item in payload]
        return store
