# AskMyDocs

Ask questions about your PDFs and notes and get answers with page citations.
A small Retrieval-Augmented Generation (RAG) app.

## How it works
1. Text is split into overlapping chunks that keep their page number.
2. BM25 (implemented from scratch in `app/retriever.py`) ranks chunks against the question.
3. The top chunks go to an LLM, which answers only from them and cites them.

## Run
On Windows: extract the ZIP and double-click `run.bat`. Don't open `index.html` directly.

Or run it manually:
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=your_key    # optional; Windows PowerShell: $env:GEMINI_API_KEY="your_key"
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000. Without a key, the app shows the matching passages.
Set `LLM_MODEL` to use a different model. With a key, the question and matching passages are sent to Google.

## Test
```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Docker
```bash
docker build -t askmydocs .
docker run -p 8000:8000 -e GEMINI_API_KEY askmydocs
```

## Limitations
- Keyword retrieval, so it can miss synonyms (next step: embeddings).
- Documents are held in memory and shared by all users; for local use, not public hosting.
- Scanned PDFs need OCR, which is not included.
