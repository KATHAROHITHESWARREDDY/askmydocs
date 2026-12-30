import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app, documents
from app.retriever import BM25, chunk_pages

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    documents.clear()


def test_chunks_overlap_and_keep_page_numbers():
    chunks = chunk_pages("a", ["one two three four five", "six"], size=3, overlap=1)
    assert [(c.page, c.text) for c in chunks] == [
        (1, "one two three"), (1, "three four five"), (2, "six")]


def test_bm25_ranks_the_relevant_page_first():
    chunks = chunk_pages("a", ["Cats sleep all day.", "Python uses indentation."])
    assert BM25(chunks).search("python indentation")[0][0].page == 2


def test_upload_then_ask():
    client.post("/upload", files={"file": ("n.txt", b"AWS Lambda runs code without servers.")})
    body = client.post("/ask", json={"question": "What is Lambda?"}).json()
    assert body["sources"][0]["file"] == "n.txt"


def test_errors():
    assert client.post("/ask", json={"question": "anything"}).status_code == 400
    assert client.post("/upload", files={"file": ("x.exe", b"hi")}).status_code == 400


def test_ai_failure_shows_the_reason(monkeypatch):
    def fail(*args):
        request = httpx.Request("POST", "https://example.test")
        response = httpx.Response(400, json=[{"error": {"message": "API key not valid"}}], request=request)
        raise httpx.HTTPStatusError("bad", request=request, response=response)

    monkeypatch.setattr("app.main.generate_answer", fail)
    client.post("/upload", files={"file": ("n.txt", b"Lambda runs code.")})
    body = client.post("/ask", json={"question": "What is Lambda?"}).json()
    assert "400: API key not valid" in body["answer"]
