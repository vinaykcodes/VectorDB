# VectorDB — FastAPI Python Edition

A lightweight, **pure-Python vector database** built with **FastAPI** — featuring custom implementations of **HNSW**, **KD-Tree**, and **BruteForce** nearest-neighbor search (zero external numerical libraries), an interactive web UI, and a local **RAG (Retrieval-Augmented Generation)** pipeline powered by **Ollama**.

---

## Table of Contents

- [Features](#features)
- [How the RAG Pipeline Works](#how-the-rag-pipeline-works)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [File Structure](#file-structure)
- [API Endpoints](#api-endpoints)
- [Tests & Benchmarks](#tests--benchmarks)
- [Troubleshooting](#troubleshooting)

---

## Features

- **Three vector search algorithms (pure Python, no NumPy/C extensions):**
  - `BruteForce` — exact linear scan `O(N·d)`
  - `KD-Tree` — exact space-partitioning search with hyperslab pruning (best in lower dimensions)
  - `HNSW` — approximate hierarchical graph search (`M=16`, `ef_construction=200`, query `ef=50`)
- **Multiple distance metrics:** `cosine`, `euclidean`, `manhattan`
- **Built-in 16D demo dataset:** 20 pre-loaded categorized vectors (`cs`, `math`, `food`, `sports`) plus `/benchmark` and `/hnsw-info` graph introspection
- **Local 768D document RAG:** auto-chunks documents (250 words, 30-word overlap), embeds with `nomic-embed-text`, indexes in HNSW, and generates answers with `llama3.2`
- **Interactive web UI & OpenAPI docs:** served at `/` and `/docs`
- **Reproducible benchmark & smoke tests:** `benchmarks/hnsw_vs_bruteforce.py` and stdlib `unittest` suite

---

## How the RAG Pipeline Works

```text
Document text ──► nomic-embed-text (Ollama) ──► 768D vector ──► HNSW index (DocumentDB)

Question ──► nomic-embed-text (Ollama) ──► 768D query vector
                                                 │
                                                 ▼
                                         HNSW top-k chunks
                                                 │
                                                 ▼
                                 (chunks + question) ──► llama3.2 (Ollama) ──► Answer
```

- **`nomic-embed-text`** converts text into 768D vectors for semantic search (it does not generate text).
- **`llama3.2`** reads the retrieved chunks and generates a grounded natural-language answer.

---

## Prerequisites

- **Python 3.11+** (tested locally on Python 3.15.0)
- **Ollama** *(optional — only required for `/doc/*` 768D RAG endpoints; all 16D demo, search, benchmark, and HNSW endpoints work without it)*

---

## Installation

```bash
# 1. Clone the repository and move into the project directory
git clone <your-repo-url>
cd VectorDB

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows (PowerShell)

# 3. Install Python dependencies
pip install -r requirements.txt
```

### Optional: Install Ollama (for `/doc/*` RAG endpoints)

Download from [ollama.com/download](https://ollama.com/download) or install via Homebrew on macOS:

```bash
brew install ollama
```

Start the server (skip if the Ollama desktop app or service is already running):

```bash
ollama serve
```

Pull the embedding and generation models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

---

## Running the App

With your virtual environment activated and from inside the project root (`VectorDB/`):

```bash
uvicorn app.main:app --reload --port 8080
```

*(Alternatively, run `python -m app.main`, which starts the same server on port `8080`.)*

Open in your browser:
- **Web UI:** http://localhost:8080
- **Swagger API docs:** http://localhost:8080/docs
- **Health/status JSON:** http://localhost:8080/status

---

## File Structure

```text
VectorDB/
├── app/
│   ├── __init__.py
│   ├── main.py                    # FastAPI entry point, CORS, lifespan, UI serving
│   ├── models.py                  # Pydantic request/response schemas
│   ├── demo_data.py               # 20 pre-loaded 16D categorized demo vectors
│   ├── algorithms/
│   │   ├── __init__.py
│   │   ├── brute_force.py         # BruteForce exact k-NN — O(N·d)
│   │   ├── kd_tree.py             # KD-Tree exact k-NN with pruning
│   │   └── hnsw.py                # HNSW approximate k-NN graph
│   ├── core/
│   │   ├── __init__.py
│   │   ├── types.py               # VectorItem and DocItem dataclasses
│   │   ├── metrics.py             # cosine, euclidean, manhattan distances
│   │   ├── chunker.py             # Sliding-window word chunker (250 / 30 overlap)
│   │   ├── vector_db.py           # Unified 16D demo DB (BF + KD-Tree + HNSW)
│   │   └── document_db.py         # 768D document DB (HNSW with BF fallback < 10)
│   ├── services/
│   │   ├── __init__.py
│   │   └── ollama.py              # Async Ollama HTTP client (httpx)
│   └── routers/
│       ├── __init__.py
│       ├── demo.py                # /search, /insert, /delete, /items, /benchmark, /hnsw-info, /stats
│       └── documents.py           # /doc/insert, /doc/list, /doc/delete, /doc/clear, /doc/ask, /doc/status
├── static/
│   └── index.html                 # Interactive frontend UI
├── benchmarks/
│   └── hnsw_vs_bruteforce.py      # Reproducible HNSW vs BruteForce CLI benchmark
├── tests/
│   ├── __init__.py
│   ├── test_algorithms.py         # Unit tests for algorithms, metrics, and chunker
│   └── test_api.py                # FastAPI TestClient smoke tests (no Ollama required)
├── .gitignore                     # Ignores .venv/, __pycache__/, .DS_Store, Icon?, .env, caches
├── pyproject.toml                 # Project metadata and pyright configuration
├── requirements.txt               # Runtime dependencies (fastapi, uvicorn, httpx, pydantic)
└── README.md
```

---

## API Endpoints

### Demo Vectors (16D)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/search?v=f1,f2,...&k=5&metric=cosine&algo=hnsw` | Run k-NN search (`algo`: `hnsw`, `kdtree`, `bruteforce`) |
| `POST` | `/insert` | Insert a 16D vector (`metadata`, `category`, `embedding`) |
| `DELETE` | `/delete/{id}` | Delete a demo vector by ID |
| `GET` | `/items` | List all demo vectors |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare BruteForce, KD-Tree, and HNSW latency (µs) |
| `GET` | `/hnsw-info` | Inspect HNSW graph layers, nodes, and edges |
| `GET` | `/stats` | Return vector count and dimensionality |

### Documents & RAG (768D)

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/doc/insert` | `{"title":"...","text":"..."}` | Auto-chunk, embed, and index a document |
| `GET` | `/doc/list` | — | List stored document chunks (truncated preview) |
| `DELETE` | `/doc/delete/{id}` | — | Delete a single document chunk |
| `DELETE` | `/doc/clear` | — | Delete all document chunks and reset the index |
| `POST` | `/doc/ask` | `{"question":"...","k":3}` | Run embed → HNSW retrieval → LLM answer |
| `GET` | `/doc/status` | — | Ollama health, model names, and doc count |
| `GET` | `/status` | — | Root status alias polled by `static/index.html` |

---

## Tests & Benchmarks

Run the unit and API smoke tests (uses Python's built-in `unittest`; no Ollama required):

```bash
python -m unittest discover -s tests -v
```

Reproduce the HNSW vs. BruteForce benchmark on synthetic unit-normalized vectors:

```bash
# Full reference run (10,000 synthetic 16D unit vectors, ~1 min)
python benchmarks/hnsw_vs_bruteforce.py

# Quick run
python benchmarks/hnsw_vs_bruteforce.py --n 1000 --queries 20 --ks 5
```

### Reference Benchmark Result

Synthetic dataset: **10,000 random unit-normalized 16D Gaussian vectors** (`seed=123`), **100 random queries** (`seed=999`), `cosine` metric, `M=16`, `ef_construction=200`, `ef=50`, Python 3.15.0 (pure Python):

| `k` | BruteForce (mean) | HNSW (mean) | Speedup | Recall@`k` |
|---|---|---|---|---|
| `5` | 18.47 ms | 2.08 ms | **8.88×** | **100.00%** |
| `10` | 18.36 ms | 2.06 ms | **8.90×** | **99.70%** |

*(Index build time: BruteForce `0.003 s`, HNSW `57.74 s`, 4 layers.)*

---

## Troubleshooting

- **`command not found: ollama`** — Install Ollama from [ollama.com/download](https://ollama.com/download) or `brew install ollama`. (The 16D demo app still runs without it.)
- **`Error: listen tcp 127.0.0.1:11434: bind: address already in use`** — Ollama is already running in the background. Skip `ollama serve` and verify with `curl http://127.0.0.1:11434/api/tags`.
- **`ModuleNotFoundError: No module named 'fastapi'`** — Make sure your virtual environment is activated (`source .venv/bin/activate`) before running `uvicorn`.
