from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from app.services.document_loader import DocumentLoader
from app.services.embedding_service import EmbeddingService
from app.services.language_model import LocalLLMService
from app.services.vector_store import VectorStore


class RAGService:
    """Coordinates document ingestion, vector indexing, and retrieval augmented answers."""

    def __init__(self) -> None:
        self.loader = DocumentLoader()
        self.embedder = EmbeddingService()
        self.llm = LocalLLMService()
        self.vector_store = VectorStore(self.embedder.model.get_sentence_embedding_dimension())

    def ingest(self, file_path: Path) -> Dict[str, int]:
        """Loads a document, stores its chunks, and returns the ingestion stats."""
        chunks = self.loader.load_and_chunk(file_path)
        if not chunks:
            return {"chunks": 0}

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed(texts)
        metadata = [
            {"text": chunk.text, "source": chunk.source, "chunk_id": chunk.chunk_id}
            for chunk in chunks
        ]
        self.vector_store.add(embeddings, metadata)
        return {"chunks": len(chunks)}

    def answer_question(self, question: str, top_k: int = 3) -> Dict[str, List[Dict]]:
        """Retrieves relevant chunks and gets an answer from the local LLM."""
        query_vector = self.embedder.embed([question])[0]
        neighbors = self.vector_store.similarity_search(query_vector, top_k=top_k)
        context = "\n\n".join(
            f"From {item['metadata']['source']} (chunk {item['metadata']['chunk_id']}):\n"
            f"{item['metadata']['text']}"
            for item in neighbors
        )
        answer = self.llm.generate_response(question, context or "No context available.")
        return {"answer": answer, "context": neighbors}
