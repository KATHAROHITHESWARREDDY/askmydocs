"""FastAPI service: upload a document, then ask questions about it."""
import io
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from .llm import generate_answer
from .retriever import BM25, chunk_pages

MAX_BYTES = 10 * 1024 * 1024
app = FastAPI(title="AskMyDocs")
# In-memory, single-user store: meant for local use and demos.
documents: dict[str, list] = {}


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def read_pages(name: str, data: bytes) -> list[str]:
    if name.lower().endswith(".pdf"):
        return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
    if name.lower().endswith((".txt", ".md")):
        return [data.decode("utf-8", errors="replace")]
    raise HTTPException(400, "Upload a .pdf, .txt or .md file")


def explain(error: Exception) -> str:
    """Short, safe description of why the AI call failed (never includes the key)."""
    if not isinstance(error, httpx.HTTPStatusError):
        return type(error).__name__
    try:
        body = error.response.json()
        body = body[0] if isinstance(body, list) else body
        detail = str(body["error"]["message"])[:200]
    except (ValueError, KeyError, IndexError, TypeError):
        detail = "no details given"
    return f"{error.response.status_code}: {detail}"


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/upload")
def upload(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    name = file.filename or ""
    try:
        pages = read_pages(name, data)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "Could not read this file")
    chunks = chunk_pages(name, pages)
    if not chunks:
        raise HTTPException(400, "No text found (scanned PDFs are not supported)")
    documents[name] = chunks
    return {"file": name, "chunks": len(chunks)}


@app.post("/ask")
def ask(body: Question):
    if not documents:
        raise HTTPException(400, "Please upload a document first, then ask me about it.")
    hits = BM25([c for chunks in documents.values() for c in chunks]).search(body.question)
    if not hits:
        return {"answer": "I couldn't find anything about that in your documents. Try asking it another way.", "sources": []}
    sources = [{"file": c.source, "page": c.page, "text": c.text} for c, _ in hits]
    try:
        answer = generate_answer(body.question, [c.text for c, _ in hits])
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as error:
        answer = "Sorry, I couldn't reach the AI just now. Here's what I found in your documents."
        answer += f" (Reason: {explain(error)})"
    return {
        "answer": answer or "I can't write a full answer without an API key, but these parts of your documents look most helpful.",
        "sources": sources,
    }
