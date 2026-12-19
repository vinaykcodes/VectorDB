# Phase 2 — Distance Metrics
# Direct 1:1 translation of the three C++ free functions in main.cpp

from __future__ import annotations
import math
from typing import Callable, List

Vector = List[float]
DistFn = Callable[[Vector, Vector], float]


def euclidean(a: Vector, b: Vector) -> float:
    """Mirrors: float euclidean(const vector<float>&, const vector<float>&)"""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cosine(a: Vector, b: Vector) -> float:
    """Mirrors: float cosine(const vector<float>&, const vector<float>&)"""
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(y * y for y in b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - dot / (na * nb)


def manhattan(a: Vector, b: Vector) -> float:
    """Mirrors: float manhattan(const vector<float>&, const vector<float>&)"""
    return sum(abs(x - y) for x, y in zip(a, b))


def get_dist_fn(metric: str) -> DistFn:
    """Mirrors: DistFn getDistFn(const string& m)"""
    return {"cosine": cosine, "euclidean": euclidean, "manhattan": manhattan}.get(
        metric, euclidean
    )
