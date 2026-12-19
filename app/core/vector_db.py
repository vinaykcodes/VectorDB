# Phase 4a — VectorDB  (demo 16D unified index)
# Mirrors: class VectorDB in main.cpp

from __future__ import annotations
import time
from typing import Dict, List

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.algorithms.kd_tree import KDTree
from app.core.metrics import DistFn, get_dist_fn
from app.core.types import VectorItem


class VectorDB:
    """
    Unified interface over BruteForce, KDTree, and HNSW for 16D demo vectors.

    Mirrors: class VectorDB { BruteForce bf; KDTree kdt; HNSW hnsw; mutex mu; }

    Thread-safety: relies on the FastAPI/Uvicorn single-worker async event loop.
    Add asyncio.Lock() here if you switch to multi-worker mode.
    """

    def __init__(self, dims: int):
        self.dims  = dims
        self.store: Dict[int, VectorItem] = {}
        self.bf    = BruteForce()
        self.kdt   = KDTree(dims)
        self.hnsw  = HNSW(M=16, ef_construction=200, seed=42)
        self._next = 1

    # ── write ops ──────────────────────────────────────────────────────

    def insert(
        self, metadata: str, category: str, emb: List[float], dist: DistFn
    ) -> int:
        """
        Mirrors:
          int insert(string meta, string cat, vector<float> emb, DistFn dist) {
              VectorItem v{nextId++, meta, cat, emb};
              store[v.id]=v; bf.insert(v); kdt.insert(v); hnsw.insert(v,dist);
              return v.id; }
        """
        v = VectorItem(id=self._next, metadata=metadata, category=category, emb=emb)
        self._next += 1
        self.store[v.id] = v
        self.bf.insert(v)
        self.kdt.insert(v)
        self.hnsw.insert(v, dist)
        return v.id

    def remove(self, id_: int) -> bool:
        """
        Mirrors:
          bool remove(int id) {
              store.erase(id); bf.remove(id); hnsw.remove(id);
              kdt.rebuild(remaining); return true; }
        """
        if id_ not in self.store:
            return False
        del self.store[id_]
        self.bf.remove(id_)
        self.hnsw.remove(id_)
        self.kdt.rebuild(list(self.store.values()))   # full rebuild (same as C++)
        return True

    # ── queries ────────────────────────────────────────────────────────

    def search(self, q: List[float], k: int, metric: str, algo: str) -> dict:
        """
        Dispatches to the chosen algorithm and returns hits + timing.

        Mirrors: SearchOut search(q, k, metric, algo)
        """
        dist = get_dist_fn(metric)
        t0   = time.perf_counter()

        if algo == "bruteforce":
            raw = self.bf.knn(q, k, dist)
        elif algo == "kdtree":
            raw = self.kdt.knn(q, k, dist)
        else:                               # default → hnsw  (ef=50, same as C++)
            raw = self.hnsw.knn(q, k, 50, dist)

        us = int((time.perf_counter() - t0) * 1_000_000)

        hits = []
        for d, id_ in raw:
            if id_ in self.store:
                item = self.store[id_]
                hits.append({
                    "id":        item.id,
                    "metadata":  item.metadata,
                    "category":  item.category,
                    "embedding": item.emb,
                    "distance":  round(d, 6),
                })
        return {"hits": hits, "timeUs": us, "algo": algo, "metric": metric}

    def benchmark(self, q: List[float], k: int, metric: str) -> dict:
        """
        Run all 3 algos and compare timing.
        Mirrors: BenchOut benchmark(q, k, metric)
        """
        dist = get_dist_fn(metric)

        def timed(fn):
            t = time.perf_counter()
            fn()
            return int((time.perf_counter() - t) * 1_000_000)

        return {
            "bruteForceUs": timed(lambda: self.bf.knn(q, k, dist)),
            "kdTreeUs":     timed(lambda: self.kdt.knn(q, k, dist)),
            "hnswUs":       timed(lambda: self.hnsw.knn(q, k, 50, dist)),
            "n":            len(self.store),
        }

    def all(self) -> List[dict]:
        return [
            {"id": v.id, "metadata": v.metadata,
             "category": v.category, "embedding": v.emb}
            for v in self.store.values()
        ]

    def hnsw_info(self) -> dict:
        return self.hnsw.get_info()

    def __len__(self) -> int:
        return len(self.store)
