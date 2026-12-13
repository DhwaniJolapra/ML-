import sqlite3
from pathlib import Path
from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "nexusiq.db"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(MODEL_NAME)

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
        """)
        conn.execute("PRAGMA foreign_keys = ON")

def save_document(filename: str, chunks: list[str]) -> int:
    model = get_model()
    vectors = model.encode(chunks, normalize_embeddings=True)
    with connect() as conn:
        cur = conn.execute("INSERT INTO documents(filename) VALUES (?)", (filename,))
        doc_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO chunks(document_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
            [
                (doc_id, i, chunk, np.asarray(vectors[i], dtype=np.float32).tobytes())
                for i, chunk in enumerate(chunks)
            ],
        )
    return int(doc_id)

def list_documents():
    with connect() as conn:
        rows = conn.execute("""
            SELECT d.id, d.filename, d.created_at, COUNT(c.id) AS chunks
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id ORDER BY d.id DESC
        """).fetchall()
    return [dict(row) for row in rows]

def search_chunks(query: str, top_k: int = 5):
    model = get_model()
    query_vector = model.encode([query], normalize_embeddings=True)[0]
    with connect() as conn:
        rows = conn.execute("""
            SELECT c.document_id, c.chunk_index, c.text, c.embedding, d.filename
            FROM chunks c JOIN documents d ON d.id = c.document_id
        """).fetchall()
    if not rows:
        return []
    scored = []
    for row in rows:
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        score = float(np.dot(query_vector, vector))
        scored.append({
            "document_id": row["document_id"],
            "filename": row["filename"],
            "chunk_index": row["chunk_index"],
            "text": row["text"],
            "score": score,
        })
    return sorted(scored, key=lambda x: x["score"], reverse=True)[:top_k]

def delete_document(document_id: int) -> bool:
    with connect() as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return cur.rowcount > 0
