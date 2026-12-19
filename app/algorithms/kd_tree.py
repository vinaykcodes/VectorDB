# Phase 3b — KD-Tree  O(log N) exact search
# Mirrors: class KDTree in main.cpp

from __future__ import annotations
import heapq
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from app.core.metrics import DistFn
from app.core.types import VectorItem


@dataclass
class KDNode:
    """Mirrors: struct KDNode { VectorItem item; KDNode* left; KDNode* right; }"""
    item:  VectorItem
    left:  Optional["KDNode"] = field(default=None, repr=False)
    right: Optional["KDNode"] = field(default=None, repr=False)


class KDTree:
    """
    Binary space-partitioning tree; axes cycle through all dimensions.
    Exact k-NN with hyperslab pruning — degrades in high dims (>20D).

    C++ equivalent: class KDTree { KDNode* root; int dims; }
    """

    def __init__(self, dims: int):
        self.dims = dims
        self.root: Optional[KDNode] = None

    # ── write ops ──────────────────────────────────────────────────────

    def insert(self, v: VectorItem) -> None:
        """Mirrors: void insert(const VectorItem& v) { root = ins(root, v, 0); }"""
        self.root = self._insert(self.root, v, 0)

    def _insert(self, node: Optional[KDNode], v: VectorItem, depth: int) -> KDNode:
        """
        Mirrors:
          KDNode* ins(KDNode* n, const VectorItem& v, int d) {
              if (!n) return new KDNode(v);
              int ax = d % dims;
              if (v.emb[ax] < n->item.emb[ax]) n->left  = ins(n->left,  v, d+1);
              else                              n->right = ins(n->right, v, d+1);
              return n; }
        """
        if node is None:
            return KDNode(item=v)
        ax = depth % self.dims
        if v.emb[ax] < node.item.emb[ax]:
            node.left  = self._insert(node.left,  v, depth + 1)
        else:
            node.right = self._insert(node.right, v, depth + 1)
        return node

    def rebuild(self, items: List[VectorItem]) -> None:
        """
        Mirrors: void rebuild(const vector<VectorItem>& items) { destroy(root); ... }
        Called after every delete (same as C++).
        """
        self.root = None
        for v in items:
            self.root = self._insert(self.root, v, 0)

    # ── query ──────────────────────────────────────────────────────────

    def knn(self, q: List[float], k: int, dist: DistFn) -> List[Tuple[float, int]]:
        """
        Returns k nearest (distance, id) pairs, sorted ascending.
        Uses a max-heap (negated values) to track the current k best candidates.

        Mirrors:
          vector<pair<float,int>> knn(const vector<float>& q, int k, DistFn dist)
        """
        heap: List[Tuple[float, int]] = []   # max-heap via negation
        self._knn(self.root, q, k, 0, dist, heap)
        # heap contains (-dist, id); convert and sort ascending
        results = [(-neg_d, id_) for neg_d, id_ in heap]
        results.sort(key=lambda x: x[0])
        return results

    def _knn(self, node: Optional[KDNode], q: List[float], k: int,
             depth: int, dist: DistFn, heap: list) -> None:
        """
        Mirrors:
          void knn(KDNode* n, ..., priority_queue<pair<float,int>>& heap) {
              float dn = dist(q, n->item.emb);
              if (heap.size() < k || dn < heap.top().first) { heap.push({dn, n->id}); ... }
              int ax = d % dims; float diff = q[ax] - n->emb[ax];
              knn(closer, ...); if (heap.size()<k || abs(diff)<heap.top()) knn(farther,...); }
        """
        if node is None:
            return

        dn = dist(q, node.item.emb)

        # Python heapq is a MIN-heap; negate to simulate MAX-heap
        if len(heap) < k:
            heapq.heappush(heap, (-dn, node.item.id))
        elif dn < -heap[0][0]:
            heapq.heapreplace(heap, (-dn, node.item.id))

        ax   = depth % self.dims
        diff = q[ax] - node.item.emb[ax]
        closer  = node.left  if diff < 0 else node.right
        farther = node.right if diff < 0 else node.left

        self._knn(closer,  q, k, depth + 1, dist, heap)
        # Prune farther subtree unless it could contain a closer point
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, depth + 1, dist, heap)
