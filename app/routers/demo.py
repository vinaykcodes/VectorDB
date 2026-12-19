# Phase 7a — Demo Vector Router
# Mirrors the C++ demo vector HTTP handlers (svr.Get/Post/Delete) in main.cpp

from __future__ import annotations
from typing import List

from fastapi import APIRouter, HTTPException

from app.core.vector_db import VectorDB
from app.core.metrics import get_dist_fn
from app.models import InsertRequest, InsertResponse, BenchmarkResponse

router = APIRouter(tags=["Demo Vectors"])

# Injected by main.py at startup
_db: VectorDB = None   # type: ignore
DIMS: int = 16


def init_router(db: VectorDB, dims: int) -> None:
    """Called from main.py to inject the shared VectorDB instance."""
    global _db, DIMS
    _db  = db
    DIMS = dims


def _parse_vector(v_str: str, dims: int) -> List[float]:
    """
    Replaces: parseVec(req.get_param_value("v"))
    Parses a comma-separated float string into a list.
    """
    try:
        q = [float(x.strip()) for x in v_str.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(400, "Invalid vector format — expected comma-separated floats")
    if len(q) != dims:
        raise HTTPException(400, f"Need a {dims}-dimensional vector, got {len(q)}")
    return q


# ── GET /search ─────────────────────────────────────────────────────────────

@router.get("/search")
def search(
    v:      str,
    k:      int = 5,
    metric: str = "cosine",
    algo:   str = "hnsw",
):
    """
    K-NN search over the 16D demo vectors.
    Response fields match what index.html reads (line 538-539):
      data.results   (not data.hits)
      data.latencyUs (not data.timeUs)
    """
    q = _parse_vector(v, DIMS)
    raw = _db.search(q, k, metric, algo)
    # Rename fields to match frontend expectations
    return {
        "results":   raw["hits"],      # HTML: data.results
        "latencyUs": raw["timeUs"],    # HTML: data.latencyUs
        "algo":      raw["algo"],
        "metric":    raw["metric"],
    }


# ── POST /insert ─────────────────────────────────────────────────────────────

@router.post("/insert", status_code=201, response_model=InsertResponse)
def insert_vector(body: InsertRequest):
    """
    Insert a new 16D demo vector.
    Mirrors: svr.Post("/insert", [&](req, res) { ... })
    """
    if len(body.embedding) != DIMS:
        raise HTTPException(400, f"Embedding must be {DIMS}-dimensional")
    dist = get_dist_fn("cosine")
    id_  = _db.insert(body.metadata, body.category, body.embedding, dist)
    return InsertResponse(id=id_, inserted=True)


# ── DELETE /delete/{id} ───────────────────────────────────────────────────────

@router.delete("/delete/{id_}")
def delete_vector(id_: int):
    """
    Delete a demo vector by ID.
    Mirrors: svr.Delete("/delete/:id", [&](req, res) { ... })
    """
    if not _db.remove(id_):
        raise HTTPException(404, f"Vector {id_} not found")
    return {"deleted": id_}


# ── GET /items ────────────────────────────────────────────────────────────────

@router.get("/items")
def list_items():
    """
    List all demo vectors.
    Returns a flat array — the frontend does: allItems = await r.json()
    and then maps v.embedding directly (line 512 of index.html).
    """
    return _db.all()   # flat array, not {"items": [...]}


# ── GET /benchmark ────────────────────────────────────────────────────────────

@router.get("/benchmark", response_model=BenchmarkResponse)
def benchmark(v: str, k: int = 5, metric: str = "cosine"):
    """
    Run all 3 algorithms on the same query vector and return timing in µs.
    Mirrors: svr.Get("/benchmark", [&](req, res) { ... })
    """
    q = _parse_vector(v, DIMS)
    return _db.benchmark(q, k, metric)


# ── GET /hnsw-info ────────────────────────────────────────────────────────────

@router.get("/hnsw-info")
def hnsw_info():
    """
    Return HNSW graph structure and layer statistics.
    Mirrors: svr.Get("/hnsw-info", [&](req, res) { ... })
    """
    return _db.hnsw_info()


# ── GET /stats ────────────────────────────────────────────────────────────────

@router.get("/stats")
def stats():
    """
    Database statistics.
    Mirrors: svr.Get("/stats", [&](req, res) { ... })
    """
    return {
        "demoVectors": len(_db),
        "dims":        DIMS,
    }
