"""Reproducible benchmark: HNSW vs BruteForce on synthetic unit vectors.

Usage:
    python3 benchmarks/hnsw_vs_bruteforce.py
    python3 benchmarks/hnsw_vs_bruteforce.py --n 10000 --dims 16 --queries 100 --ef 50
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.algorithms.brute_force import BruteForce
from app.algorithms.hnsw import HNSW
from app.core.metrics import get_dist_fn
from app.core.types import VectorItem


def gen_unit_vectors(n: int, dims: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    vectors: list[list[float]] = []
    for _ in range(n):
        v = [rng.gauss(0.0, 1.0) for _ in range(dims)]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        vectors.append([x / norm for x in v])
    return vectors


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def run_benchmark(
    n: int,
    dims: int,
    n_queries: int,
    ks: list[int],
    ef: int,
    m: int,
    ef_construction: int,
    metric: str,
) -> None:
    dist_fn = get_dist_fn(metric)
    print(
        f"Building index: N={n}, dims={dims}, metric={metric}, "
        f"M={m}, ef_construction={ef_construction}, seed=42"
    )
    data = gen_unit_vectors(n, dims, seed=123)
    queries = gen_unit_vectors(n_queries, dims, seed=999)

    bf = BruteForce()
    hnsw = HNSW(M=m, ef_construction=ef_construction, seed=42)

    t0 = time.perf_counter()
    for i, emb in enumerate(data):
        bf.insert(VectorItem(id=i, metadata="", category="", emb=emb))
    bf_build_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for i, emb in enumerate(data):
        hnsw.insert(VectorItem(id=i, metadata="", category="", emb=emb), dist_fn)
    hnsw_build_s = time.perf_counter() - t0

    print(
        f"Build time: BF={bf_build_s:.3f}s, HNSW={hnsw_build_s:.2f}s "
        f"(top_layer={hnsw.top_layer})"
    )

    for k in ks:
        k_eff = min(k, n)
        _ = bf.knn(queries[0], k_eff, dist_fn)
        _ = hnsw.knn(queries[0], k_eff, ef, dist_fn)

        bf_ms: list[float] = []
        hnsw_ms: list[float] = []
        recalls: list[float] = []

        for q in queries:
            t0 = time.perf_counter()
            bf_res = bf.knn(q, k_eff, dist_fn)
            bf_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            hnsw_res = hnsw.knn(q, k_eff, ef, dist_fn)
            hnsw_ms.append((time.perf_counter() - t0) * 1000.0)

            bf_ids = {id_ for _, id_ in bf_res}
            hnsw_ids = {id_ for _, id_ in hnsw_res}
            recalls.append(len(bf_ids & hnsw_ids) / k_eff)

        bf_mean, bf_med, bf_p95 = (
            statistics.mean(bf_ms),
            statistics.median(bf_ms),
            percentile(bf_ms, 95),
        )
        hnsw_mean, hnsw_med, hnsw_p95 = (
            statistics.mean(hnsw_ms),
            statistics.median(hnsw_ms),
            percentile(hnsw_ms, 95),
        )
        recall = statistics.mean(recalls) * 100.0

        print(f"\n--- Results: N={n}, dims={dims}, k={k_eff}, ef={ef}, queries={n_queries} ---")
        print(f"BF   query: mean={bf_mean:.2f} ms, median={bf_med:.2f} ms, p95={bf_p95:.2f} ms")
        print(f"HNSW query: mean={hnsw_mean:.2f} ms, median={hnsw_med:.2f} ms, p95={hnsw_p95:.2f} ms")
        print(f"Speedup:    mean={bf_mean / hnsw_mean:.2f}x, median={bf_med / hnsw_med:.2f}x")
        print(f"Recall@{k_eff}:  {recall:.2f}%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark HNSW vs BruteForce k-NN search")
    parser.add_argument("--n", type=int, default=10000, help="Number of indexed synthetic vectors")
    parser.add_argument("--dims", type=int, default=16, help="Vector dimensionality")
    parser.add_argument("--queries", type=int, default=100, help="Number of random query vectors")
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10], help="Top-k values to evaluate")
    parser.add_argument("--ef", type=int, default=50, help="HNSW query beam width")
    parser.add_argument("--m", type=int, default=16, help="HNSW max neighbors per layer")
    parser.add_argument("--ef-construction", type=int, default=200, help="HNSW build beam width")
    parser.add_argument(
        "--metric",
        choices=["cosine", "euclidean", "manhattan"],
        default="cosine",
        help="Distance metric",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        n=args.n,
        dims=args.dims,
        n_queries=args.queries,
        ks=args.ks,
        ef=args.ef,
        m=args.m,
        ef_construction=args.ef_construction,
        metric=args.metric,
    )
