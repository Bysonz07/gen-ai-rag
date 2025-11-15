## Gen AI RAG Demo

A compact FastAPI application that demonstrates how to glue together document ingestion, an embedding-backed vector database, and a Retrieval Augmented Generation (RAG) chat endpoint powered by a local Hugging Face model.

### Features

- Upload `.txt`, `.docx`/`.docsx`, or `.pdf` documents and chunk them for retrieval.
- Encode chunks with `sentence-transformers` and store them inside an in-memory FAISS vector index.
- Retrieve the most relevant passages for a user question and ground a `flan-t5-base` response.
- Chat endpoint keeps a running history so you can ask follow-up questions in the same session.

### Getting Started

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try the automatically generated Swagger UI.

### How It Works

1. **DocumentLoader** parses PDFs, Word docs, and raw text, and slices them into overlapping segments.
2. **EmbeddingService** converts each chunk into a dense vector (`all-MiniLM-L6-v2`), feeding those vectors into **VectorStore**, a FAISS-backed similarity index.
3. **RAGService** retrieves the top-k chunks for a question, builds a grounded prompt, and asks **LocalLLMService** (Flan-T5) to answer succinctly.
4. **ChatService** stores each turn so the API can return both the latest answer and conversation history.

This layout keeps every concern in its own class with docstrings describing the overall responsibility, making the project a reference for integrating GenAI, RAG, and vector databases in Python.
