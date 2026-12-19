# Shared dataclasses used across the whole project

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List


@dataclass
class VectorItem:
    id:       int
    metadata: str
    category: str
    emb:      List[float]


@dataclass
class DocItem:
    id:    int
    title: str
    text:  str
    emb:   List[float]
