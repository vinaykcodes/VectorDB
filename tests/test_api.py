"""Smoke tests for FastAPI routes (no Ollama instance required)."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from app.main import DIMS, app


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_serve_ui(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/html", res.headers.get("content-type", ""))

    def test_items_and_stats(self) -> None:
        items_res = self.client.get("/items")
        stats_res = self.client.get("/stats")
        self.assertEqual(items_res.status_code, 200)
        self.assertEqual(stats_res.status_code, 200)
        items = items_res.json()
        stats = stats_res.json()
        self.assertIsInstance(items, list)
        self.assertEqual(stats["demoVectors"], len(items))
        self.assertEqual(stats["dims"], DIMS)

    def test_search_and_benchmark(self) -> None:
        q = ",".join(["0.5"] * DIMS)
        s_res = self.client.get(f"/search?v={q}&k=5&metric=cosine&algo=hnsw")
        self.assertEqual(s_res.status_code, 200)
        s_data = s_res.json()
        self.assertEqual(len(s_data["results"]), 5)
        self.assertIn("latencyUs", s_data)

        b_res = self.client.get(f"/benchmark?v={q}&k=5&metric=cosine")
        self.assertEqual(b_res.status_code, 200)
        b_data = b_res.json()
        for key in ("bruteForceUs", "kdTreeUs", "hnswUs", "n"):
            self.assertIn(key, b_data)

    def test_insert_and_delete_vector(self) -> None:
        emb = [0.1] * DIMS
        ins = self.client.post(
            "/insert",
            json={"metadata": "unit test vector", "category": "test", "embedding": emb},
        )
        self.assertEqual(ins.status_code, 201)
        new_id = ins.json()["id"]

        delete_res = self.client.delete(f"/delete/{new_id}")
        self.assertEqual(delete_res.status_code, 200)
        self.assertEqual(delete_res.json()["deleted"], new_id)

        missing_res = self.client.delete(f"/delete/{new_id}")
        self.assertEqual(missing_res.status_code, 404)

    def test_bad_vector_dim_returns_400(self) -> None:
        res = self.client.get("/search?v=0.1,0.2&k=3")
        self.assertEqual(res.status_code, 400)

    def test_hnsw_info_and_doc_list(self) -> None:
        info = self.client.get("/hnsw-info")
        self.assertEqual(info.status_code, 200)
        self.assertIn("nodeCount", info.json())

        docs = self.client.get("/doc/list")
        self.assertEqual(docs.status_code, 200)
        self.assertIn("chunks", docs.json())


if __name__ == "__main__":
    unittest.main()
