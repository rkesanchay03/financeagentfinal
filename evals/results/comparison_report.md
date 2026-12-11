# FinSight AI Evaluation Results (100-Question Annual Report Benchmark)

| Metric | Step 1 Baseline (`pypdf` + Dense) | Step 2 Upgraded (Tables + Hybrid BM25 + Cross-Encoder + Filters) |
|---|---:|---:|
| Per-Doc / Filtered Chunk Recall@5 | 45.0% | **54.0%** |
| Per-Doc / Filtered Top-5 Context Recall@5 | 54.0% | **68.0%** |
| Source Page Recall@5 | N/A (no page metadata) | **86.0%** |
| Corpus-Wide Unfiltered Context Recall@5 | 54.0% | **68.0%** |
| RAGAS Answer Faithfulness | 0.0% (0 scored) | **0.0%** (0 scored) |
| Out-of-Scope Refusal Rate | N/A | **60.0%** (6/10) |

## Category Recall@5 Breakdown

| Category | Step 1 Per-Doc | Step 2 Filtered | Step 1 Corpus | Step 2 Corpus |
|---|---:|---:|---:|---:|
| `exact_entity_or_code` | 56.5% | **69.6%** | 56.5% | **69.6%** |
| `multi_detail` | 30.0% | **20.0%** | 30.0% | **20.0%** |
| `narrative` | 65.0% | **60.0%** | 65.0% | **60.0%** |
| `table_numeric` | 34.0% | **51.1%** | 34.0% | **51.1%** |
