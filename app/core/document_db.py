# Phase 4b — DocumentDB  (HNSW over real 768D Ollama embeddings)
# Mirrors: class DocumentDB in main.cpp

from __future__ import annotations
from typing import Dict, List

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.core.metrics import cosine
from app.core.types import DocItem, VectorItem


class DocumentDB:
    """
    HNSW-only index for real Ollama embeddings (768D).
    Falls back to BruteForce for < 10 items (same threshold as C++).

    Mirrors: class DocumentDB { HNSW hnsw; BruteForce bf; unordered_map<int,DocItem> store; }
    """

    def __init__(self):
        self.store: Dict[int, DocItem] = {}
        self.hnsw  = HNSW(M=16, ef_construction=200, seed=42)
        self.bf    = BruteForce()
        self._next = 1
        self._dims = 0

    # ── write ops ──────────────────────────────────────────────────────

    def insert(self, title: str, text: str, emb: List[float]) -> int:
        """
        Mirrors:
          int insert(string title, string text, vector<float> emb) {
              if (dims==0) dims = emb.size();
              DocItem item{nextId++, title, text, emb};
              hnsw.insert({item.id, title, "doc", emb}, cosine);
              bf.insert({item.id, title, "doc", emb}); }
        """
        if self._dims == 0:
            self._dims = len(emb)
        item = DocItem(id=self._next, title=title, text=text, emb=emb)
        self._next += 1
        self.store[item.id] = item

        vi = VectorItem(id=item.id, metadata=title, category="doc", emb=emb)
        self.hnsw.insert(vi, cosine)
        self.bf.insert(vi)
        return item.id

    def remove(self, id_: int) -> bool:
        """Mirrors: bool remove(int id)"""
        if id_ not in self.store:
            return False
        del self.store[id_]
        self.hnsw.remove(id_)
        self.bf.remove(id_)
        return True

    # ── query ──────────────────────────────────────────────────────────

    def search(
        self, q: List[float], k: int, max_dist: float = 0.7
    ) -> List[dict]:
        """
        Semantic search — top-k most similar chunks filtered by max_dist.

        Mirrors:
          vector<pair<float,DocItem>> search(q, k, max_dist=0.7f) {
              raw = (store.size()<10) ? bf.knn(q,k,cosine) : hnsw.knn(q,k,50,cosine);
              filter d <= max_dist; }
        """
        if not self.store:
            return []

        raw = (
            self.bf.knn(q, k, cosine)
            if len(self.store) < 10
            else self.hnsw.knn(q, k, 50, cosine)
        )

        out = []
        for d, id_ in raw:
            if id_ in self.store and d <= max_dist:
                item = self.store[id_]
                out.append({
                    "id":       item.id,
                    "title":    item.title,
                    "text":     item.text,
                    "distance": round(d, 6),
                })
        return out

    def all(self) -> List[dict]:
        return [
            {"id": v.id, "title": v.title, "text": v.text[:200]}
            for v in self.store.values()
        ]

    def __len__(self) -> int:
        return len(self.store)
