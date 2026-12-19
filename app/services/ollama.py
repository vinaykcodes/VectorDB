# Phase 5 — Ollama Client  (async)
# Replaces the blocking httplib::Client calls in OllamaClient (main.cpp)
# with non-blocking httpx.AsyncClient — compatible with FastAPI's async event loop.

from __future__ import annotations
from typing import List

import httpx


class OllamaClient:
    """
    Async HTTP wrapper around the local Ollama API.

    C++ equivalent: class OllamaClient { httplib::Client cli; string embedModel, genModel; }

    Key difference from C++:
      C++ used blocking httplib::Client.Get / .Post which froze the server thread.
      Python uses async httpx.AsyncClient — requests are awaited without blocking
      other FastAPI requests in the event loop.
    """

    def __init__(self, host: str = "http://127.0.0.1:11434"):
        self.host        = host
        self.embed_model = "nomic-embed-text"   # mirrors: string embedModel
        self.gen_model   = "llama3.2"           # mirrors: string genModel

    # ── health ─────────────────────────────────────────────────────────

    async def is_available(self) -> bool:
        """
        Mirrors: bool isAvailable() { cli.Get("/api/tags"); return res && res->status==200; }
        Timeout: 3 seconds (same as C++ set_connection_timeout(2,0))
        """
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                r = await client.get(f"{self.host}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    # ── embedding ──────────────────────────────────────────────────────

    async def embed(self, text: str) -> List[float]:
        """
        POST /api/embeddings → returns the embedding vector.

        Mirrors:
          vector<float> embed(const string& text) {
              body = {\"model\":embedModel, \"prompt\":text};
              res = cli.Post(\"/api/embeddings\", body, \"application/json\");
              return parseEmbedding(res->body); }

        Timeout: 30 seconds (same as C++ set_read_timeout(30,0))
        """
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                r = await client.post(
                    f"{self.host}/api/embeddings",
                    json={"model": self.embed_model, "prompt": text},
                )
                r.raise_for_status()
                return r.json().get("embedding", [])
        except Exception:
            return []

    # ── generation ─────────────────────────────────────────────────────

    async def generate(self, prompt: str) -> str:
        """
        POST /api/generate (stream=false) → returns the full response text.

        Mirrors:
          string generate(const string& prompt) {
              body = {\"model\":genModel, \"prompt\":prompt, \"stream\":false};
              res = cli.Post(\"/api/generate\", body, \"application/json\");
              return parseResponse(res->body); }

        Timeout: 180 seconds (same as C++ set_read_timeout(180,0) — LLMs can be slow)
        """
        try:
            async with httpx.AsyncClient(timeout=180) as client:
                r = await client.post(
                    f"{self.host}/api/generate",
                    json={
                        "model":  self.gen_model,
                        "prompt": prompt,
                        "stream": False,
                    },
                )
                r.raise_for_status()
                return r.json().get("response", "")
        except Exception:
            return "ERROR: Ollama unavailable. Run: ollama serve"
