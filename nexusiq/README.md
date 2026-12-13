# NexusIQ — Document Intelligence & Semantic Retrieval

NexusIQ is a document knowledge engine. Upload PDF, TXT or Markdown files, split them into overlapping chunks, create local sentence embeddings, and retrieve the most relevant passages for a question with source-level references.

## Current MVP scope

- Document ingestion for PDF, TXT and Markdown
- Text extraction and overlapping chunking
- Local embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Cosine-similarity retrieval
- Source filename, chunk index and similarity score returned with each result
- Simple browser interface
- SQLite persistence

**Honest limitation:** This first version is retrieval-first. It returns supporting passages rather than generating an LLM answer. This avoids presenting unsupported generated claims as facts. A grounded answer-generation layer can be added after retrieval is tested.

## Run locally

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. The embedding model downloads the first time it is used, so the first upload/search may take longer.

## API

- `GET /health` — health check
- `POST /documents` — upload a PDF/TXT/MD file (`multipart/form-data`, field `file`)
- `GET /documents` — list indexed documents
- `DELETE /documents/{id}` — remove a document
- `POST /ask` — retrieve relevant passages

Example request:

```json
{
  "question": "What are the main findings?",
  "top_k": 5
}
```

## Architecture

1. **Ingestion:** FastAPI receives a document and validates its type and size.
2. **Extraction:** `pypdf` extracts PDF text; text formats are decoded as UTF-8.
3. **Chunking:** Text is divided into overlapping word windows.
4. **Embedding:** Sentence Transformers encodes each chunk into a normalized vector.
5. **Persistence:** SQLite stores documents, chunks and vector bytes.
6. **Retrieval:** The query is embedded and ranked against stored vectors using cosine similarity (dot product of normalized vectors).
7. **Evidence:** The API returns ranked passages with source metadata.

## Next engineering milestones

- Add automated tests for chunking, ingestion and API validation.
- Add document-level access controls and robust deletion.
- Add background ingestion for large documents.
- Evaluate retrieval quality with a small labelled question set (Recall@K / MRR).
- Add an optional LLM answer layer that cites retrieved passages and explicitly handles insufficient evidence.
- Add Docker and CI.

## Resume wording — only after you have run and tested it

**NexusIQ | Document Intelligence & Semantic Retrieval**
- Built a document retrieval application that ingests PDF and text files, generates sentence embeddings and indexes overlapping text chunks for semantic search.
- Implemented a FastAPI and SQLite backend that returns ranked evidence passages with source-level references using cosine-similarity retrieval.

Do not claim LLM-generated answers, production deployment, evaluation results or scalability until those features have actually been implemented and tested.
