# Phase 7 — Pydantic Request / Response Models
# Replaces manual JSON string building + extractStr/parseVec in C++

from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field


# ── Request models ──────────────────────────────────────────────────────────

class InsertRequest(BaseModel):
    """Replaces: bool parseBody(body, meta, cat, emb)"""
    metadata:  str
    category:  str = ""
    embedding: List[float]


class DocInsertRequest(BaseModel):
    """Replaces: extractStr(body, "title") + extractStr(body, "text")"""
    title: str
    text:  str


class DocAskRequest(BaseModel):
    """Replaces: extractStr(body, "question") + extractInt(body, "k", 3)"""
    question: str
    k:        int = Field(default=3, ge=1, le=20)


# ── Response models (optional — used for /docs schema generation) ───────────

class HitModel(BaseModel):
    id:        int
    metadata:  str
    category:  str
    embedding: List[float]
    distance:  float


class SearchResponse(BaseModel):
    hits:   List[HitModel]
    timeUs: int
    algo:   str
    metric: str


class BenchmarkResponse(BaseModel):
    bruteForceUs: int
    kdTreeUs:     int
    hnswUs:       int
    n:            int


class InsertResponse(BaseModel):
    id:       int
    inserted: bool


class DocChunk(BaseModel):
    id:       int
    title:    str
    text:     str
    distance: Optional[float] = None


class DocAskResponse(BaseModel):
    answer:  str
    context: List[DocChunk]


class StatusResponse(BaseModel):
    ollamaOnline: bool
    embedModel:   str
    genModel:     str
