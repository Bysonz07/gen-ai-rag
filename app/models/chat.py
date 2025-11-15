from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


class ChatRequest(BaseModel):
    question: str = Field(..., description="Natural language question about the ingested files.")
    top_k: int = Field(3, ge=1, le=10, description="How many document chunks to retrieve.")


class ChatTurn(BaseModel):
    question: str
    answer: str


class RetrievedContext(BaseModel):
    score: float
    metadata: dict


class ChatResponse(BaseModel):
    turn: ChatTurn
    history: List[ChatTurn]
    context: List[RetrievedContext]
