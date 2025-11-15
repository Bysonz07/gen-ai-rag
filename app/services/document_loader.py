from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from docx import Document as DocxDocument
from PyPDF2 import PdfReader


@dataclass
class DocumentChunk:
    """Container that keeps together a text chunk and its provenance metadata."""

    text: str
    source: str
    chunk_id: int


class DocumentLoader:
    """Loads supported file types and creates overlapping text chunks for downstream RAG steps."""

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def load_and_chunk(self, file_path: Path) -> List[DocumentChunk]:
        """Reads a file, normalizes whitespace, and slices it into overlapping chunks."""
        text = self._read_file(file_path).strip()
        normalized = " ".join(text.split())
        return list(self._chunk_text(normalized, file_path.name))

    def _read_file(self, file_path: Path) -> str:
        """Dispatches to a parser based on extension."""
        suffix = file_path.suffix.lower()
        if suffix == ".txt":
            return file_path.read_text(encoding="utf-8")
        if suffix in {".docx", ".docsx"}:
            return self._read_docx(file_path)
        if suffix == ".pdf":
            return self._read_pdf(file_path)
        raise ValueError(f"Unsupported file format: {suffix}")

    def _read_docx(self, file_path: Path) -> str:
        """Extracts text from a Word document by concatenating paragraph contents."""
        doc = DocxDocument(str(file_path))
        paragraphs = [para.text for para in doc.paragraphs if para.text]
        return "\n".join(paragraphs)

    def _read_pdf(self, file_path: Path) -> str:
        """Extracts text from a PDF document, page by page."""
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    def _chunk_text(self, text: str, source: str) -> Iterable[DocumentChunk]:
        """Yields overlapping chunks that keep the reference to the original document."""
        if not text:
            return
        chunk_id = 0
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            yield DocumentChunk(text=chunk_text, source=source, chunk_id=chunk_id)
            chunk_id += 1
            start += max(self.chunk_size - self.chunk_overlap, 1)
