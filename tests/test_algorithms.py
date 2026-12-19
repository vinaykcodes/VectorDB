"""Unit tests for BruteForce, KDTree, HNSW, distance metrics, and chunker."""

from __future__ import annotations

import math
import random
import unittest

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.algorithms.kd_tree import KDTree
from app.core.chunker import chunk_text
from app.core.metrics import cosine, euclidean, manhattan
from app.core.types import VectorItem


def _unit_vectors(n: int, dims: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    out: list[list[float]] = []
    for _ in range(n):
        v = [rng.gauss(0.0, 1.0) for _ in range(dims)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / norm for x in v])
    return out


class TestMetrics(unittest.TestCase):
    def test_zero_distance_identical_vectors(self) -> None:
        v = [0.5, -0.5, 0.5, -0.5]
        self.assertAlmostEqual(cosine(v, v), 0.0, places=6)
        self.assertAlmostEqual(euclidean(v, v), 0.0, places=6)
        self.assertAlmostEqual(manhattan(v, v), 0.0, places=6)

    def test_cosine_zero_vector_safe(self) -> None:
        self.assertEqual(cosine([0.0, 0.0], [1.0, 0.0]), 1.0)


class TestChunker(unittest.TestCase):
    def test_empty_and_short_text(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   "), [])
        self.assertEqual(chunk_text("short text here", chunk_words=10, overlap_words=2), ["short text here"])

    def test_overlap_chunking(self) -> None:
        text = " ".join(f"w{i}" for i in range(10))
        chunks = chunk_text(text, chunk_words=5, overlap_words=2)
        self.assertEqual(chunks[0], "w0 w1 w2 w3 w4")
        self.assertEqual(chunks[1], "w3 w4 w5 w6 w7")
        self.assertEqual(chunks[-1].split()[-1], "w9")


class TestAlgorithms(unittest.TestCase):
    def setUp(self) -> None:
        self.dims = 8
        self.vectors = _unit_vectors(200, self.dims, seed=1)
        self.query = _unit_vectors(1, self.dims, seed=2)[0]
        self.items = [
            VectorItem(id=i, metadata=f"v{i}", category="test", emb=emb)
            for i, emb in enumerate(self.vectors)
        ]

    def test_kdtree_matches_bruteforce_euclidean(self) -> None:
        bf = BruteForce()
        kdt = KDTree(self.dims)
        for item in self.items:
            bf.insert(item)
            kdt.insert(item)

        bf_ids = [id_ for _, id_ in bf.knn(self.query, 5, euclidean)]
        kdt_ids = [id_ for _, id_ in kdt.knn(self.query, 5, euclidean)]
        self.assertEqual(kdt_ids, bf_ids)

    def test_hnsw_high_recall_and_remove(self) -> None:
        bf = BruteForce()
        hnsw = HNSW(M=16, ef_construction=200, seed=42)
        for item in self.items:
            bf.insert(item)
            hnsw.insert(item, cosine)

        bf_ids = {id_ for _, id_ in bf.knn(self.query, 5, cosine)}
        hnsw_ids = {id_ for _, id_ in hnsw.knn(self.query, 5, 50, cosine)}
        self.assertGreaterEqual(len(bf_ids & hnsw_ids) / 5, 0.8)

        target_id = next(iter(hnsw_ids))
        hnsw.remove(target_id)
        after_ids = {id_ for _, id_ in hnsw.knn(self.query, 5, 50, cosine)}
        self.assertNotIn(target_id, after_ids)
        self.assertEqual(len(hnsw), len(self.items) - 1)


if __name__ == "__main__":
    unittest.main()
