# Phase 3a — BruteForce  O(N·d)
# Mirrors: class BruteForce in main.cpp

from __future__ import annotations
from typing import List, Tuple

from app.core.metrics import DistFn
from app.core.types import VectorItem


class BruteForce:
    """
    Exact nearest-neighbour by linear scan.
    C++ equivalent: class BruteForce { vector<VectorItem> items; }
    """

    def __init__(self):
        self.items: List[VectorItem] = []

    # ── write ops ──────────────────────────────────────────────────────

    def insert(self, v: VectorItem) -> None:
        """Mirrors: void insert(const VectorItem& v) { items.push_back(v); }"""
        self.items.append(v)

    def remove(self, id_: int) -> None:
        """Mirrors: void remove(int id) { items.erase(...) }"""
        self.items = [v for v in self.items if v.id != id_]

    # ── query ──────────────────────────────────────────────────────────

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        """
        Returns k nearest (distance, id) pairs, sorted ascending.
        Mirrors:
          vector<pair<float,int>> knn(const vector<float>& q, int k, DistFn dist)
        """
        scored = [(dist(q, v.emb), v.id) for v in self.items]
        scored.sort(key=lambda x: x[0])
        return scored[:k]

    def __len__(self) -> int:
        return len(self.items)
