# FinSight AI Evaluation Suite

This directory contains the reproducible evaluation benchmark and harness for measuring retrieval and generation quality across every stage of the FinSight AI production upgrade.

## Benchmark Dataset (`annual_reports_eval.json`)

- **Size:** 100 verified Q&A pairs (25 per annual report)
- **Source Filings (1,376 total pages):**
  - `RIL_AR_2025.pdf` — Reliance Industries Limited Integrated Annual Report FY 2024–25 (146 pages)
  - `AIRTEL_AR_2025.pdf` — Bharti Airtel Integrated Report & Annual Financial Statements FY 2024–25 (257 pages)
  - `HDFCBANK_AR_2025.pdf` — HDFC Bank Integrated Annual Report FY 2024–25 (590 pages)
  - `INFY_AR_2026.pdf` — Infosys Integrated Annual Report FY 2025–26 (383 pages)
- **Question Categories:**
  - `table_numeric` (47): Financial statements, KPI tables, ratios, YoY figures
  - `exact_entity_or_code` (23): DINs, auditor registrations, statutory sections, block IDs, subsidiary tables
  - `narrative` (20): Strategy, risk mitigation, ESG/sustainability programs
  - `multi_detail` (10): Multi-fact cross-segment/committee queries

Every ground-truth item stores `source_page`, `evidence_text`, and canonical `key_facts`, verified deterministically against the source PDF pages via:

```bash
python evals/validate_eval.py
```

## Metrics Tracked

1. **Per-Document Retrieval Recall@5:** Fraction of questions where at least one of the top-5 chunks retrieved from the target PDF contains all ground-truth `key_facts`.
2. **Corpus-Wide Retrieval Recall@5:** Fraction of questions where at least one of the top-5 chunks retrieved across *all 4 PDFs combined* (without metadata filtering) matches the target PDF and contains all `key_facts`.
3. **RAGAS Answer Faithfulness:** LLM-as-judge (`ragas.metrics.collections.Faithfulness`) fraction of claims in the generated RAG answer grounded strictly in the top-5 retrieved contexts.

## Running the Baseline Evaluation

```bash
python evals/run_eval.py
```

Outputs are written to `evals/results/baseline_step1.json` and `evals/results/baseline_step1_summary.md`.
