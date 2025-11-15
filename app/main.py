from __future__ import annotations

import shutil
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.models.chat import ChatRequest, ChatResponse, ChatTurn, HealthResponse, UploadResponse
from app.services.chat_service import ChatService
from app.services.rag_service import RAGService

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx", ".docsx"}

app = FastAPI(title="Gen AI RAG Demo", version="0.1.0")
rag_service = RAGService()
chat_service = ChatService(rag_service)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Simple endpoint that lets the caller know the API has started."""
    return HealthResponse(status="ok")


@app.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """Receives a document, stores it on disk, and triggers ingestion."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file extension.")

    safe_name = Path(file.filename).name
    destination = UPLOAD_DIR / safe_name
    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    stats = rag_service.ingest(destination)
    return UploadResponse(filename=safe_name, chunks_indexed=stats["chunks"])


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """RAG powered chat endpoint."""
    result = chat_service.ask(request.question, top_k=request.top_k)
    history_models: List[ChatTurn] = [ChatTurn(**turn) for turn in result["history"]]
    return ChatResponse(
        turn=ChatTurn(**result["turn"]),
        history=history_models,
        context=result["context"],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
