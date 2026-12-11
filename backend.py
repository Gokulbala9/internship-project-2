"""
Astrology Bot — Python FastAPI + SQLite + Local PDF Vector RAG Backend
Run with: python backend.py  (or: uvicorn backend:app --reload)
"""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import sqlite3
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import fitz  # PyMuPDF
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
DB_PATH = os.path.join(BASE_DIR, "astrology_bot.db")
DOCS_PATH = os.path.join(BASE_DIR, "astrology_docs.txt")
PDF_PATH = os.path.join(
    BASE_DIR,
    "Brihat Parasara Hora Sastra with English Translation Girish Chand Sharma Volume 1.pdf",
)
VECTOR_CACHE_PATH = os.path.join(BASE_DIR, "rag_vectors.pkl")
RAG_THRESHOLD = 0.62

app = FastAPI(title="Astrology Bot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS app_kv (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def read_kv(key: str, default: Any = None) -> Any:
    conn = get_db()
    row = conn.execute("SELECT value FROM app_kv WHERE key = ?", (key,)).fetchone()
    conn.close()
    return json.loads(row["value"]) if row else default


def write_kv(key: str, value: Any) -> None:
    conn = get_db()
    conn.execute("INSERT OR REPLACE INTO app_kv (key, value) VALUES (?, ?)", (key, json.dumps(value)))
    conn.commit()
    conn.close()


def extract_pdf_chunks(pdf_path: str, chunk_size: int = 700, overlap: int = 100) -> List[str]:
    doc = fitz.open(pdf_path)
    full_text = []
    for page in doc:
        txt = page.get_text("text")
        if txt:
            full_text.append(txt)
    doc.close()
    joined = " ".join(" ".join(full_text).split())
    chunks = []
    start = 0
    while start < len(joined):
        end = start + chunk_size
        chunk = joined[start:end].strip()
        if len(chunk) > 40:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed_text(text: str) -> List[float]:
    api_key = (os.getenv("GEMINI_EMBEDDING_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")
    emb_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
    from google import genai

    client = genai.Client(api_key=api_key)
    res = client.models.embed_content(model=emb_model, contents=text)
    return list(res.embeddings[0].values)


def ensure_rag_index() -> List[Dict[str, Any]]:
    if not os.path.exists(DOCS_PATH):
        return []
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        txt = f.read()
    sig = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    if read_kv("rag_hash") == sig:
        cached = read_kv("rag_vectors", [])
        if cached:
            return cached
    chunks = [b.strip() for b in txt.replace("\r\n", "\n").split("\n\n") if len(b.strip()) > 25]
    vectors = [{"id": i, "text": ch, "vector": embed_text(ch)} for i, ch in enumerate(chunks)]
    write_kv("rag_hash", sig)
    write_kv("rag_vectors", vectors)
    return vectors


init_db()


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "htm.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "framework": "FastAPI", "database": DB_PATH, "vector_cache": VECTOR_CACHE_PATH}


@app.get("/api/chat/history")
def get_chat_history():
    return read_kv("chat_history", [])


@app.delete("/api/chat/history")
def clear_chat_history():
    write_kv("chat_history", [])
    return {"status": "cleared"}


@app.post("/api/chat")
def ai_assistant_chat(req: ChatRequest):
    msg_raw = (req.message or "").strip()
    if not msg_raw:
        return {"reply": "Ask me something about Vedic Astrology from Brihat Parasara Hora Sastra!"}

    chat_history = read_kv("chat_history", [])

    def save_and_return(reply_text: str, provider: str = "rag"):
        chat_history.append({"role": "user", "text": msg_raw, "time": datetime.now(timezone.utc).isoformat()})
        chat_history.append({"role": "assistant", "text": reply_text, "time": datetime.now(timezone.utc).isoformat()})
        write_kv("chat_history", chat_history[-50:])
        return {"reply": reply_text, "provider": provider}

    try:
        vectors = ensure_rag_index()
        if not vectors:
            return save_and_return("Content not found. Please ask me only about astrology.", provider="rag-no-match")

        q_vec = embed_text(msg_raw)
        scored = [(cosine_sim(q_vec, item["vector"]), item["text"]) for item in vectors]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score = scored[0][0]

        if best_score < RAG_THRESHOLD:
            return save_and_return("Content not found. Please ask me only about astrology.", provider="rag-no-match")

        top3_context = "\n\n".join(text for _, text in scored[:3])
        from google import genai

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY", "").strip())
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
        recent_turns = "\n".join(
            f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['text']}"
            for h in chat_history[-6:]
        )
        prompt = (
            "You are a Vedic Astrology AI Assistant. Answer the user's question ONLY using the CONTEXT below. "
            "If the CONTEXT does not directly answer the question, reply ONLY with: Content not found. Please ask me only about astrology.\n\n"
            f"CONTEXT (Top 3 Matches):\n{top3_context}\n\n"
            f"PREVIOUS CONVERSATION:\n{recent_turns or 'None'}\n\n"
            f"USER QUESTION: {msg_raw}"
        )
        response = client.models.generate_content(model=model_name, contents=prompt)
        if response and response.text:
            return save_and_return(response.text.strip(), provider="gemini-rag-top3")
        return save_and_return("Gemini returned an empty response.", provider="gemini-error")
    except Exception as exc:
        return save_and_return(f"RAG/Gemini Error: {exc}", provider="gemini-error")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend:app", host="127.0.0.1", port=8000, reload=True)
