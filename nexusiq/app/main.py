from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .store import init_db, save_document, list_documents, search_chunks, delete_document
from .ingest import extract_text, chunk_text

app = FastAPI(
    title="NexusIQ",
    description="A source-grounded knowledge engine for searching your documents.",
    version="0.1.0",
)

@app.on_event("startup")
def startup():
    init_db()

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)

@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")

@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "uploaded-file"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, "Supported formats: PDF, TXT and Markdown.")
    raw = await file.read()
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(413, "File exceeds the 15 MB upload limit.")
    try:
        text = extract_text(raw, suffix)
    except Exception as exc:
        raise HTTPException(422, f"Could not read this file: {exc}")
    if not text.strip():
        raise HTTPException(422, "No readable text was found in this file.")
    chunks = chunk_text(text)
    doc_id = save_document(filename, chunks)
    return {"document_id": doc_id, "filename": filename, "chunks_indexed": len(chunks)}

@app.get("/documents")
def documents():
    return {"documents": list_documents()}

@app.delete("/documents/{document_id}")
def remove_document(document_id: int):
    if not delete_document(document_id):
        raise HTTPException(404, "Document not found.")
    return {"deleted": document_id}

@app.post("/ask")
def ask(request: AskRequest):
    results = search_chunks(request.question, request.top_k)
    if not results:
        return {
            "question": request.question,
            "answer": "I couldn't find relevant passages in your uploaded documents.",
            "sources": [],
            "mode": "retrieval-only",
        }
    # The MVP deliberately returns evidence instead of inventing an answer.
    # A grounded LLM generation layer can be added after retrieval is validated.
    evidence = "\n\n".join(
        f"[{i+1}] {item['text']}" for i, item in enumerate(results)
    )
    return {
        "question": request.question,
        "answer": "Relevant evidence found in your documents. Review the cited passages below.",
        "evidence": evidence,
        "sources": [
            {
                "citation": f"[{i+1}]",
                "document": item["filename"],
                "chunk": item["chunk_index"],
                "similarity": round(item["score"], 4),
                "text": item["text"],
            }
            for i, item in enumerate(results)
        ],
        "mode": "retrieval-only",
    }

@app.get("/health")
def health():
    return {"status": "ok", "service": "NexusIQ"}
