# Phase 7b — Documents & RAG Router
# Mirrors the /doc/* HTTP handlers in main.cpp

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.core.document_db import DocumentDB
from app.core.chunker import chunk_text
from app.services.ollama import OllamaClient
from app.models import DocInsertRequest, DocAskRequest

router = APIRouter(prefix="/doc", tags=["Documents & RAG"])

# Injected by main.py at startup
_doc_db: DocumentDB   = None   # type: ignore
_ollama: OllamaClient = None   # type: ignore


def init_router(doc_db: DocumentDB, ollama: OllamaClient) -> None:
    """Called from main.py to inject shared instances."""
    global _doc_db, _ollama
    _doc_db = doc_db
    _ollama = ollama


# ── POST /doc/insert ─────────────────────────────────────────────────────────

@router.post("/insert")
async def doc_insert(body: DocInsertRequest):
    """
    Embed a document with Ollama (nomic-embed-text) and store chunks in HNSW.
    Long texts are auto-chunked: 250 words, 30-word overlap.

    Mirrors:
      svr.Post("/doc/insert", [&](req, res) {
          chunks = chunkText(text);
          for chunk: emb = ollama.embed(chunk); docDB.insert(title, chunk, emb); })

    Key difference: embedding is now async (non-blocking).
    """
    chunks = chunk_text(body.text)
    ids    = []
    failed = 0

    for chunk in chunks:
        emb = await _ollama.embed(chunk)
        if not emb:
            failed += 1
            continue
        id_ = _doc_db.insert(body.title, chunk, emb)
        ids.append(id_)

    if not ids:
        raise HTTPException(
            502,
            "Ollama embedding failed for all chunks — is Ollama running? "
            "Run: ollama serve"
        )

    return {
        "insertedChunks": len(ids),
        "failedChunks":   failed,
        "ids":            ids,
        "title":          body.title,
    }


# ── GET /doc/list ─────────────────────────────────────────────────────────────

@router.get("/list")
def doc_list():
    """
    List all stored document chunks (text truncated to 200 chars).
    Mirrors: svr.Get("/doc/list", [&](req, res) { ... })
    """
    return {"chunks": _doc_db.all(), "count": len(_doc_db)}


# ── DELETE /doc/delete/{id} ───────────────────────────────────────────────────

@router.delete("/delete/{id_}")
def doc_delete(id_: int):
    """
    Delete a document chunk by ID.
    Mirrors: svr.Delete("/doc/delete/:id", [&](req, res) { ... })
    """
    if not _doc_db.remove(id_):
        raise HTTPException(404, f"Document chunk {id_} not found")
    return {"deleted": id_}


# ── DELETE /doc/clear  (wipe ALL chunks) ──────────────────────────────────────

@router.delete("/clear")
def doc_clear():
    """
    Delete ALL document chunks at once and reset the DocumentDB.
    Useful for starting fresh without restarting the server.
    """
    count = len(_doc_db)
    # Reset all internal state
    _doc_db.store.clear()
    _doc_db.hnsw.__init__(M=16, ef_construction=200, seed=42)
    _doc_db.bf.__init__()
    _doc_db._next = 1
    _doc_db._dims = 0
    return {"cleared": count, "message": f"Deleted all {count} document chunks"}


# ── POST /doc/ask ─────────────────────────────────────────────────────────────

@router.post("/ask")
async def doc_ask(body: DocAskRequest):
    """
    RAG pipeline — 3 async steps:
      1. Embed the question   (ollama.embed)
      2. HNSW semantic search (doc_db.search)
      3. LLM generation       (ollama.generate)

    Response fields match what index.html reads:
      d.answer, d.contexts (array), d.model
      Each context: { title, text, distance }
    """
    # Step 1 — embed question
    q_emb = await _ollama.embed(body.question)
    if not q_emb:
        raise HTTPException(502, "Failed to embed question — is Ollama running?")

    # Step 2 — retrieve relevant chunks
    chunks = _doc_db.search(q_emb, body.k)
    if not chunks:
        return {
            "answer":   "No relevant documents found. Please insert documents first.",
            "contexts": [],
            "model":    _ollama.gen_model,
        }

    # Step 3 — build RAG prompt and generate
    context_text = "\n\n".join(
        f"[{i + 1}] {c['title']}:\n{c['text']}"
        for i, c in enumerate(chunks)
    )
    prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context. If the answer is not in the context, say so.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {body.question}\n\nANSWER:"
    )
    answer = await _ollama.generate(prompt)

    return {
        "answer":   answer,
        "contexts": chunks,          # HTML reads d.contexts (not d.context)
        "model":    _ollama.gen_model,  # HTML shows d.model in the answer label
    }



# ── GET /status ───────────────────────────────────────────────────────────────

@router.get("/status")
async def status():
    """
    Check Ollama availability and report model names.
    Mirrors: svr.Get("/status", [&](req, res) { ... })
    """
    alive = await _ollama.is_available()
    return {
        "ollamaAvailable": alive,
        "embedModel":      _ollama.embed_model,
        "genModel":        _ollama.gen_model,
        "docCount":        len(_doc_db),
        "docDims":         _doc_db._dims or None,
    }
