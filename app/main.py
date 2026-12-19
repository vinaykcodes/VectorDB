# Phase 9 — FastAPI Application Entry Point
# Wires all routers, initialises global state, serves the existing index.html

from __future__ import annotations
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.core.vector_db import VectorDB
from app.core.document_db import DocumentDB
from app.services.ollama import OllamaClient
from app.demo_data import load_demo
import app.routers.demo      as demo_router
import app.routers.documents as doc_router

DIMS = 16

# ── Global singletons ────────────────────────────────────────────────────────
# In-memory, single-worker. Add asyncio.Lock inside DB classes if you switch
# to multi-worker (--workers N) mode.

db     = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()          # points to http://127.0.0.1:11434 by default


# ── Lifespan (replaces deprecated @app.on_event) ─────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    load_demo(db)
    demo_router.init_router(db, DIMS)
    doc_router.init_router(doc_db, ollama)

    alive = await ollama.is_available()
    print("=== VectorDB Engine (Python / FastAPI) ===")
    print("http://localhost:8080")
    print(f"{len(db)} demo vectors | {DIMS} dims | HNSW + KD-Tree + BruteForce")
    print(f"Ollama: {'ONLINE' if alive else 'OFFLINE (install from ollama.com)'}")
    if alive:
        print(f"  embed: {ollama.embed_model}   gen: {ollama.gen_model}")
    print("Docs:  http://localhost:8080/docs")
    yield
    # Shutdown (nothing to clean up for in-memory DBs)


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "VectorDB API — Python Edition",
    description = (
        "HNSW + KD-Tree + BruteForce vector search ported from C++ to FastAPI.\n\n"
        "Same REST contract as the original C++ server at localhost:8080."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)

# CORS — mirrors: cors(res) helper in C++
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(demo_router.router)    # /search /insert /delete /items /benchmark /hnsw-info /stats
app.include_router(doc_router.router)     # /doc/insert /doc/list /doc/delete /doc/ask /doc/status


# ── Top-level /status  (what the frontend polls every 5s) ────────────────────
# The C++ server exposed /status at the root. Our doc router puts it at /doc/status.
# This alias keeps the frontend working without any HTML edits.

@app.get("/status", include_in_schema=False)
async def root_status():
    """Top-level status — polled by the frontend Ollama badge every 5s."""
    alive = await ollama.is_available()
    return {
        "ollamaAvailable": alive,          # field name the HTML checks
        "embedModel":      ollama.embed_model,
        "genModel":        ollama.gen_model,
        "docCount":        len(doc_db),    # shown in the Ollama status box
        "docDims":         doc_db._dims or None,
    }


# ── Serve frontend ─────────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui():
    """
    Reads static/index.html fresh on every request — edit the file and just refresh the browser.
    """
    index_path = os.path.join(_ROOT, "static", "index.html")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse(
        "<h1>VectorDB API (Python)</h1>"
        "<p>No static/index.html found. Visit <a href='/docs'>/docs</a></p>"
    )

# ── Dev entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8080, reload=True)
