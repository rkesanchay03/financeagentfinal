# FinSight AI — Equity & Document Intelligence Agent

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit)](https://finsightaii.streamlit.app/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/rkesanchay03/financeagentfinal)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)

> **FinSight AI** is a Streamlit-based financial research assistant that unifies live NSE/BSE equity analysis (`yfinance` + Plotly candlesticks) with an **advanced Hybrid RAG** pipeline (PyMuPDF table extraction, BM25 + dense RRF, Cross-Encoder reranking, page-level citations, and low-confidence refusal) over corporate annual reports.

---

## 📌 Problem Statement

Equity research suffers from **data fragmentation**:
1. **Structured Market Data** (live prices, P/E, ROE, 52-week ranges, analyst targets) lives on market terminals.
2. **Unstructured Corporate Filings** (management commentary, risk frameworks, footnote tables) live inside 100–600 page PDF annual reports where naive `PyPDF` chunking mangles financial tables and dense-only search misses exact codes/numbers.

**FinSight AI** solves both in one interface with strict prompt grounding, deterministic ticker routing, and verifiable page-number citations.

---

## 🏛 Architecture & Request Flow

```
                             ┌────────────────────────────┐
                             │    Streamlit UI (app.py)   │
                             └─────────────┬──────────────┘
                                           │
                 ┌─────────────────────────┴─────────────────────────┐
                 │                                                   │
         [PDF/TXT Uploaded]                                  [No Document Active]
                 │                                                   │
                 ▼                                                   ▼
┌─────────────────────────────────┐                   ┌─────────────────────────────┐
│    Hybrid RAG Engine            │                   │   Semantic Intent Router    │
│    (backend/ingestion.py +      │                   │   (backend/llm_service.py)  │
│     backend/vector_store.py)    │                   └──────────────┬──────────────┘
├─────────────────────────────────┤                                  │
│ 1. PyMuPDF + Markdown Tables    │              ┌───────────────────┼───────────────────┐
│ 2. Metadata: company/year/page  │              ▼                   ▼                   ▼
│ 3. BM25 + Dense (RRF, k=50)     │       ["new_report"]       ["follow_up"]      ["general_query"]
│ 4. Cross-Encoder Rerank (top 5) │              │                   │                   │
│ 5. Low-Confidence Refusal Gate  │              ▼                   ▼                   │
└────────────────┬────────────────┘     ┌────────────────┐   ┌───────────────┐         │
                 │                      │ yfinance +     │   │ Cached Stock  │         │
                 │                      │ tenacity Retry │   │ Context (RAM) │         │
                 │                      └────────┬───────┘   └───────┬───────┘         │
                 │                               │                   │                   │
                 └───────────────────────────────┴───────────────────┴───────────────────┘
                                                 │
                                                 ▼
                                ┌─────────────────────────────────┐
                                │    Google Gemini 2.5 Flash      │
                                │  (with 1.5-Flash 503/429 retry) │
                                └────────────────┬────────────────┘
                                                 │
                                                 ▼
                      ┌────────────────────────────────────────────────────┐
                      │  Markdown Report + Plotly Chart + Page Citations   │
                      └────────────────────────────────────────────────────┘
```

---

## 📊 Verified Benchmark Results (100-Question Annual Report Eval)

Evaluated on **100 verified Q&A pairs** across **4 Indian listed-company annual reports (1,376 pages)**:
- `RIL_AR_2025.pdf` (Reliance Industries FY25 — 146 pages)
- `AIRTEL_AR_2025.pdf` (Bharti Airtel FY25 — 257 pages)
- `HDFCBANK_AR_2025.pdf` (HDFC Bank FY25 — 590 pages)
- `INFY_AR_2026.pdf` (Infosys FY26 — 383 pages)

| Metric | Baseline (`pypdf` + Dense-only) | Current (Tables + Hybrid BM25 + Cross-Encoder + Filters) |
|---|---:|---:|
| **Top-5 Context Recall@5** | 54.0% | **68.0%** (+14.0%) |
| **Single-Chunk Recall@5** | 45.0% | **54.0%** (+9.0%) |
| **Numeric Table Recall@5** (`table_numeric`) | 34.0% | **51.1%** (+17.1%) |
| **Exact Code / Entity Recall@5** (`exact_entity_or_code`) | 56.5% | **69.6%** (+13.1%) |
| **Source-Page Recall@5** | N/A | **86.0%** (86/100 pages) |
| **Out-of-Scope Pre-LLM Refusal** | N/A | **60.0%** (6/10 refused before LLM call) |

*(Reproducible via `python -u -m evals.run_eval --mode both --retrieval-only` — full results in [comparison_report.md](evals/results/comparison_report.md).)*

---

## ⚡ Key Engineering Highlights

1. **Table-Aware PDF Ingestion (`backend/ingestion.py`):**
   - Uses **PyMuPDF (`fitz`)** with a fast tabular heuristic (`_looks_tabular`) to extract financial tables as header-preserved **Markdown tables**, keeping row labels aligned with numbers.
   - Tags every chunk with `company`, `fiscal_year`, `section`, `page_number`, and `chunk_type` (`text` | `table`).

2. **Hybrid Search + Cross-Encoder Reranking (`backend/vector_store.py`):**
   - **Sparse (`BM25Okapi`):** Financial-aware tokenizer (`tokenize_for_bm25`) normalizes Indian comma notation (`10,71,174` → `1071174`) and preserves codes (`CBM-2001/1`, `115BAA`, `25.17%`).
   - **Dense (`BAAI/bge-small-en-v1.5` / Gemini):** Vectorized NumPy cosine similarity.
   - **Reciprocal Rank Fusion (RRF) + Cross-Encoder:** Fuses top-50 dense and BM25 candidates and reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2` to select the top-5 chunks.
   - **Confidence Refusal & Page Citations:** Queries scoring below the calibrated Cross-Encoder threshold (`2.2`) are refused before calling the LLM; answered queries include inline `[doc_filename, p. X]` citations.

3. **Intent-Based Semantic Router (`backend/llm_service.py`):**
   - Explicit NSE/BSE tickers (`.NS`, `.BSE`, `.BO`) bypass APIs locally.
   - Natural-language queries are classified via embedding cosine similarity into `new_report`, `follow_up`, or `general_query`, skipping LLM text generation for routing.

4. **Resilient Market Telemetry (`backend/stock_service.py`):**
   - `yfinance` calls are wrapped with strict timeouts, `tenacity` exponential backoff retries, and in-memory TTL caching (`backend/cache.py`).

---

## 📂 Repository Structure

```bash
financeagentfinal/
├── app.py                      # Streamlit UI, sidebar metadata filters, Plotly charts, citations
├── backend/
│   ├── config.py               # Centralized Pydantic settings & thresholds
│   ├── ingestion.py            # PyMuPDF text + Markdown table extraction & metadata chunking
│   ├── embeddings.py           # Local SentenceTransformer (GPU/CPU) & Gemini REST embeddings
│   ├── vector_store.py         # Hybrid BM25 + Dense RRF + Cross-Encoder + metadata filtering
│   ├── llm_service.py          # SemanticRouter, page-cited RAG, refusal guardrail, Gemini retries
│   ├── stock_service.py        # Hardened yfinance client with timeout, tenacity retries & cache
│   ├── cache.py                # TTL cache (Redis-ready with in-memory fallback)
│   └── schemas.py              # Pydantic models for filters, citations, and RAG responses
├── evals/
│   ├── annual_reports_eval.json # 100 verified Q&A pairs across 4 annual reports
│   ├── unanswerable_eval.json   # 10 out-of-scope refusal test queries
│   ├── validate_eval.py         # Deterministic PDF page ground-truth validator
│   ├── run_eval.py              # Step 1 vs Step 2 benchmark runner
│   └── results/                 # Saved JSON & Markdown benchmark reports
├── tests/                      # 15 pytest unit & retrieval tests
├── scripts/
│   └── download_reports.py     # Reproducible downloader for the 4 public annual reports
├── requirements.txt            # Runtime dependencies
└── requirements-dev.txt        # Test & evaluation dependencies
```

---

## ⚙️ Local Setup & Run

```bash
# 1. Clone & enter repo
git clone https://github.com/rkesanchay03/financeagentfinal.git
cd financeagentfinal

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure .env
cp .env.template .env
# Add your GEMINI_API_KEY inside .env

# 4. Launch Streamlit
streamlit run app.py
```

---

## 🧪 Running Tests & Evals

```bash
# Run unit & retrieval test suite (15 tests)
pytest -v

# Download the 4 public annual reports & validate the 100-question eval set
python scripts/download_reports.py
python evals/validate_eval.py

# Run baseline vs hybrid+rerank Recall@5 & refusal benchmark
python -u -m evals.run_eval --mode both --retrieval-only
```
