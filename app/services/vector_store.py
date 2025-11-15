from __future__ import annotations

from typing import Dict, List

import faiss
import numpy as np


class VectorStore:
    """Lightweight FAISS-backed similarity store that keeps vectors and chunk metadata."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadatas: List[Dict] = []

    def add(self, embeddings: np.ndarray, metadatas: List[Dict]) -> None:
        """Adds normalized embeddings and associated metadata into the index."""
        if embeddings.size == 0:
            return
        if embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")
        self.index.add(embeddings.astype("float32"))
        self.metadatas.extend(metadatas)

    def similarity_search(self, query: np.ndarray, top_k: int = 3) -> List[Dict]:
        """Returns the metadata for the closest matching chunks."""
        if self.index.ntotal == 0:
            return []

        query = query.astype("float32").reshape(1, -1)
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))
        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            metadata = self.metadatas[idx]
            results.append({"score": float(score), "metadata": metadata})
        return results
