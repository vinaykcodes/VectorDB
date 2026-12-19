# Phase 3c — HNSW  Hierarchical Navigable Small World  O(log N) approximate
# Mirrors: class HNSW in main.cpp  (same hyper-params: M=16, ef=200, seed=42)

from __future__ import annotations
import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.core.metrics import DistFn, cosine
from app.core.types import VectorItem


@dataclass
class HNSWNode:
    """
    Mirrors:
      struct Node { VectorItem item; int maxLyr; vector<vector<int>> nbrs; };
    """
    item:      VectorItem
    max_layer: int
    # neighbors[layer] → list of neighbor IDs at that layer
    neighbors: List[List[int]] = field(default_factory=list)


class HNSW:
    """
    Hierarchical Navigable Small World graph.

    Key parameters (identical to C++ defaults):
      M              = 16   max neighbors per layer (except layer 0 uses M0=32)
      ef_construction= 200  beam width during index build
      mL             = 1/ln(M)  level generation factor
      seed           = 42   RNG seed for reproducibility

    C++ equivalent: class HNSW { unordered_map<int,Node> G; int M, M0, ef_build; float mL; }
    """

    def __init__(self, M: int = 16, ef_construction: int = 200, seed: int = 42):
        self.M               = M
        self.M0              = 2 * M                    # layer-0 max connections
        self.ef_construction = ef_construction
        self.mL              = 1.0 / math.log(M)        # level multiplier
        self.graph: Dict[int, HNSWNode] = {}
        self.entry_point: Optional[int] = None
        self.top_layer: int = -1
        self._rng = random.Random(seed)

    # ──────────────────────────────────────────────────────────────────
    #  Internal helpers
    # ──────────────────────────────────────────────────────────────────

    def _rand_level(self) -> int:
        """
        Mirrors: int randLevel() {
            uniform_real_distribution<float> u(0,1);
            return floor(-log(u(rng)) * mL); }
        """
        return int(math.floor(-math.log(self._rng.random()) * self.mL))

    def _search_layer(
        self,
        q: List[float],
        ep: int,
        ef: int,
        layer: int,
        dist: DistFn,
    ) -> List[Tuple[float, int]]:
        """
        Beam search within a single HNSW layer.
        Returns up to `ef` candidates sorted ascending by distance.

        Mirrors:
          vector<pair<float,int>> searchLayer(q, ep, ef, lyr, dist) {
              ... dual priority-queue greedy search ... }

        Python heap note:
          candidates → min-heap (closest first for expansion)
          found      → max-heap via negation (we pop the worst when > ef)
        """
        visited    = {ep}
        d0         = dist(q, self.graph[ep].item.emb)
        candidates = [(d0, ep)]            # min-heap: expand cheapest first
        found      = [(-d0, ep)]           # max-heap: evict worst when full

        while candidates:
            cd, cid = heapq.heappop(candidates)
            # Stop early: best unseen candidate is worse than worst in found
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = self.graph.get(cid)
            if node is None or layer >= len(node.neighbors):
                continue
            for nid in node.neighbors[layer]:
                if nid in visited or nid not in self.graph:
                    continue
                visited.add(nid)
                nd = dist(q, self.graph[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(candidates, (nd, nid))
                    heapq.heappush(found, (-nd, nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        # Convert max-heap back to ascending list
        result = sorted(((-neg_d, id_) for neg_d, id_ in found), key=lambda x: x[0])
        return result

    def _select_neighbors(
        self, candidates: List[Tuple[float, int]], max_m: int
    ) -> List[int]:
        """
        Mirrors: vector<int> selectNbrs(vector<pair<float,int>>& cands, int maxM)
        Simple strategy: take the closest maxM candidates.
        """
        return [id_ for _, id_ in candidates[:max_m]]

    # ──────────────────────────────────────────────────────────────────
    #  Write ops
    # ──────────────────────────────────────────────────────────────────

    def insert(self, item: VectorItem, dist: DistFn) -> None:
        """
        Full HNSW insert with beam search + bidirectional neighbor pruning.

        Mirrors: void insert(const VectorItem& item, DistFn dist) { ... }
        """
        id_  = item.id
        lvl  = self._rand_level()
        node = HNSWNode(
            item=item,
            max_layer=lvl,
            neighbors=[[] for _ in range(lvl + 1)],
        )
        self.graph[id_] = node

        # First node — just set as entry point
        if self.entry_point is None:
            self.entry_point = id_
            self.top_layer   = lvl
            return

        ep = self.entry_point

        # Greedy descent through layers above lvl (ef=1, just find entry)
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(self.graph[ep].neighbors):
                W = self._search_layer(item.emb, ep, 1, lc, dist)
                if W:
                    ep = W[0][1]

        # Beam search from min(top_layer, lvl) down to 0
        for lc in range(min(self.top_layer, lvl), -1, -1):
            W    = self._search_layer(item.emb, ep, self.ef_construction, lc, dist)
            maxM = self.M0 if lc == 0 else self.M
            sel  = self._select_neighbors(W, maxM)
            self.graph[id_].neighbors[lc] = sel

            # Bidirectional: add id_ to each selected neighbor's list, then prune
            for nid in sel:
                if nid not in self.graph:
                    continue
                n_node = self.graph[nid]
                # Grow neighbor list if needed
                while len(n_node.neighbors) <= lc:
                    n_node.neighbors.append([])
                n_node.neighbors[lc].append(id_)

                # Prune if over capacity (keep M closest)
                if len(n_node.neighbors[lc]) > maxM:
                    pruned = sorted(
                        (dist(n_node.item.emb, self.graph[c].item.emb), c)
                        for c in n_node.neighbors[lc]
                        if c in self.graph
                    )
                    n_node.neighbors[lc] = [c for _, c in pruned[:maxM]]

            if W:
                ep = W[0][1]

        # Promote entry point if new node sits higher
        if lvl > self.top_layer:
            self.top_layer   = lvl
            self.entry_point = id_

    def remove(self, id_: int) -> None:
        """
        Mirrors:
          void remove(int id) {
              for auto& [nid,nd]: G -> scrub id from all neighbor lists
              G.erase(id); }
        """
        if id_ not in self.graph:
            return
        for node in self.graph.values():
            for layer in node.neighbors:
                if id_ in layer:
                    layer.remove(id_)
        if self.entry_point == id_:
            self.entry_point = next(
                (nid for nid in self.graph if nid != id_), None
            )
        del self.graph[id_]

    # ──────────────────────────────────────────────────────────────────
    #  Query
    # ──────────────────────────────────────────────────────────────────

    def knn(
        self, q: List[float], k: int, ef: int, dist: DistFn
    ) -> List[Tuple[float, int]]:
        """
        Greedy descent to layer 0, then beam search.
        Returns k nearest (distance, id) pairs sorted ascending.

        Mirrors:
          vector<pair<float,int>> knn(q, k, ef, dist) { ... searchLayer at layer 0 ... }
        """
        if self.entry_point is None:
            return []
        ep = self.entry_point
        for lc in range(self.top_layer, 0, -1):
            if lc < len(self.graph[ep].neighbors):
                W = self._search_layer(q, ep, 1, lc, dist)
                if W:
                    ep = W[0][1]
        W = self._search_layer(q, ep, max(ef, k), 0, dist)
        return W[:k]

    # ──────────────────────────────────────────────────────────────────
    #  Introspection
    # ──────────────────────────────────────────────────────────────────

    def get_info(self) -> dict:
        """
        Returns layer statistics for the /hnsw-info endpoint.
        Mirrors: GraphInfo getInfo() { ... }
        """
        max_layer  = max(self.top_layer + 1, 1)
        nodes_per  = [0] * max_layer
        edges_per  = [0] * max_layer
        nodes_list = []
        edges_list = []

        for id_, node in self.graph.items():
            nodes_list.append({
                "id":       id_,
                "metadata": node.item.metadata,
                "category": node.item.category,
                "maxLayer": node.max_layer,
            })
            for lc in range(min(node.max_layer + 1, max_layer)):
                nodes_per[lc] += 1
                if lc < len(node.neighbors):
                    for nid in node.neighbors[lc]:
                        if id_ < nid:   # count each edge once
                            edges_per[lc] += 1
                            edges_list.append({"src": id_, "dst": nid, "layer": lc})

        return {
            "topLayer":      self.top_layer,
            "nodeCount":     len(self.graph),
            "nodesPerLayer": nodes_per,
            "edgesPerLayer": edges_per,
            "nodes":         nodes_list,
            "edges":         edges_list,
        }

    def __len__(self) -> int:
        return len(self.graph)
