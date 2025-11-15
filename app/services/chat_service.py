from __future__ import annotations

from typing import Dict, List

from app.services.rag_service import RAGService


class ChatService:
    """Maintains a lightweight chat history and routes questions through the RAG pipeline."""

    def __init__(self, rag_service: RAGService) -> None:
        self.rag_service = rag_service
        self.history: List[Dict[str, str]] = []

    def ask(self, question: str, top_k: int = 3) -> Dict:
        """Adds the user question to history, runs RAG, and records the answer."""
        rag_result = self.rag_service.answer_question(question, top_k=top_k)
        turn = {"question": question, "answer": rag_result["answer"]}
        self.history.append(turn)
        return {"turn": turn, "history": self.history, "context": rag_result["context"]}
