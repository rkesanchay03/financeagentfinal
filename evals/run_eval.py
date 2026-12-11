"""
Step 1 & Step 2 Evaluation Harness for FinSight AI.

Measures before/after RAG performance on the 100-question annual report benchmark:
  - Step 1 (Baseline): pypdf + chunk_text(1000, 200) + dense-only cosine similarity
  - Step 2 (Upgraded): PyMuPDF + Markdown table extraction + BM25/Dense RRF +
                       Cross-Encoder reranking + metadata filters + page citations + refusal

Usage:
  python -u -m evals.run_eval --mode step1
  python -u -m evals.run_eval --mode step2
  python -u -m evals.run_eval --mode both
"""

import argparse
import asyncio
import json
import os
import re
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from rag_processor import chunk_text, cosine_similarity, extract_text_from_pdf

load_dotenv()

EVAL_PATH = Path("evals/annual_reports_eval.json")
UNANSWERABLE_PATH = Path("evals/unanswerable_eval.json")
REPORTS_DIR = Path("data/reports")
CACHE_DIR = Path("evals/cache")
RESULTS_DIR = Path("evals/results")


def normalize_text(text: str) -> str:
    """Normalize ligatures, line-break hyphens, commas in numbers, and whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s+", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def is_chunk_hit(chunk_text_str: str, key_facts: list[str]) -> bool:
    """Return True if all ground-truth key_facts appear in the retrieved chunk."""
    norm_chunk = normalize_text(chunk_text_str)
    # Also compare comma-stripped numeric forms (e.g., 10,71,174 vs 1071174)
    norm_chunk_nocomma = re.sub(r"(?<=\d),(?=\d)", "", norm_chunk)
    for fact in key_facts:
        nf = normalize_text(fact)
        nf_nocomma = re.sub(r"(?<=\d),(?=\d)", "", nf)
        if nf not in norm_chunk and nf_nocomma not in norm_chunk_nocomma:
            return False
    return True


def top_k_search(
    query_vec: list[float],
    chunks: list[str],
    embeddings: list[list[float]],
    doc_labels: list[str],
    top_k: int = 5,
) -> list[tuple[str, float, str]]:
    """Pure-Python cosine similarity search matching V1 SimpleVectorStore."""
    scored = [
        (chunk, cosine_similarity(query_vec, emb), label)
        for chunk, emb, label in zip(chunks, embeddings, doc_labels)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def _extract_one_baseline(pdf_path_str: str) -> tuple[str, list[str], float]:
    t0 = time.time()
    p = Path(pdf_path_str)
    raw = extract_text_from_pdf(str(p))
    return p.name, chunk_text(raw, chunk_size=1000, chunk_overlap=200), round(time.time() - t0, 2)


def load_or_build_baseline_chunks() -> dict[str, list[str]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / "baseline_chunks.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    pdf_paths = [str(p) for p in sorted(REPORTS_DIR.glob("*.pdf"))]
    chunks_by_doc: dict[str, list[str]] = {}
    with ProcessPoolExecutor(max_workers=min(4, len(pdf_paths))) as pool:
        for name, chunks, elapsed in pool.map(_extract_one_baseline, pdf_paths):
            print(f"  [Step1 pypdf] {name}: {len(chunks)} chunks in {elapsed}s", flush=True)
            chunks_by_doc[name] = chunks

    cache_file.write_text(json.dumps(chunks_by_doc), encoding="utf-8")
    return chunks_by_doc


def _embed_or_load(cache_file: Path, texts: list[str], is_query: bool = False) -> np.ndarray:
    from backend.embeddings import embed_texts

    if cache_file.exists():
        arr = np.load(cache_file)["embeddings"]
        if len(arr) == len(texts):
            return arr

    t0 = time.time()
    vecs = embed_texts(texts, provider="local", is_query=is_query, use_cache=False)
    arr = np.asarray(vecs, dtype=np.float32)
    np.savez_compressed(cache_file, embeddings=arr)
    print(f"  Embedded {len(texts)} items -> {cache_file.name} in {time.time() - t0:.2f}s", flush=True)
    return arr


def _fast_cosine_top_k(
    q_vec: np.ndarray,
    mat: np.ndarray,
    chunks: list[str],
    labels: list[str],
    top_k: int = 5,
) -> list[tuple[str, float, str]]:
    sims = mat @ q_vec
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [(chunks[int(i)], float(sims[int(i)]), labels[int(i)]) for i in top_idx]


def run_step1_baseline(
    items: list[dict], top_k: int = 5, skip_ragas: bool = False, retrieval_only: bool = False
) -> dict:
    from llm_analyzer import answer_rag_question

    print("\n=== RUNNING STEP 1 BASELINE (pypdf + fixed 1000/200 + dense-only) ===", flush=True)
    chunks_by_doc = load_or_build_baseline_chunks()

    doc_mats: dict[str, np.ndarray] = {}
    all_chunks: list[str] = []
    all_mats: list[np.ndarray] = []
    all_labels: list[str] = []

    for doc_name, chunks in sorted(chunks_by_doc.items()):
        mat = _embed_or_load(CACHE_DIR / f"step1_emb_{doc_name}.npz", chunks, is_query=False)
        doc_mats[doc_name] = mat
        all_chunks.extend(chunks)
        all_mats.append(mat)
        all_labels.extend([doc_name] * len(chunks))

    corpus_mat = np.vstack(all_mats)
    query_mat = _embed_or_load(
        CACHE_DIR / "step1_query_emb.npz",
        [it["question"] for it in items],
        is_query=True,
    )

    contexts_by_id: dict[str, list[str]] = {}
    records: list[dict] = []
    for idx, item in enumerate(items):
        q_id = item["id"]
        doc_name = item["doc_filename"]
        q_vec = query_mat[idx]
        doc_chunks = chunks_by_doc[doc_name]

        doc_hits = _fast_cosine_top_k(
            q_vec, doc_mats[doc_name], doc_chunks, [doc_name] * len(doc_chunks), top_k=top_k
        )
        per_doc_hit = any(is_chunk_hit(text, item["key_facts"]) for text, _, _ in doc_hits)
        per_doc_merged_hit = is_chunk_hit(" ".join(text for text, _, _ in doc_hits), item["key_facts"])
        contexts_by_id[q_id] = [text for text, _, _ in doc_hits]

        corpus_hits = _fast_cosine_top_k(q_vec, corpus_mat, all_chunks, all_labels, top_k=top_k)
        corpus_hit = any(
            (lbl == doc_name and is_chunk_hit(text, item["key_facts"]))
            for text, _, lbl in corpus_hits
        )
        corpus_merged_hit = is_chunk_hit(
            " ".join(text for text, _, lbl in corpus_hits if lbl == doc_name),
            item["key_facts"],
        )

        records.append(
            {
                "id": q_id,
                "company": item["company"],
                "doc_filename": doc_name,
                "category": item["category"],
                "per_doc_recall_at_5": int(per_doc_hit),
                "per_doc_merged_recall_at_5": int(per_doc_merged_hit),
                "corpus_recall_at_5": int(corpus_hit),
                "corpus_merged_recall_at_5": int(corpus_merged_hit),
            }
        )

    retrieval_summary = _summarize_retrieval(records)
    print(
        f"[Step 1 Retrieval] Per-Doc Chunk Recall@{top_k}: {retrieval_summary['per_doc_recall_at_5']*100:.1f}% | "
        f"Context Recall@{top_k}: {retrieval_summary['per_doc_merged_recall_at_5']*100:.1f}% | "
        f"Corpus Chunk Recall@{top_k}: {retrieval_summary['corpus_recall_at_5']*100:.1f}%",
        flush=True,
    )

    if retrieval_only:
        report = {
            "pipeline": "step1_baseline",
            "retrieval": retrieval_summary,
            "faithfulness": {"scored_count": 0, "failed_count": 0, "mean_faithfulness": 0.0, "by_category": {}, "by_company": {}, "scores": {}},
        }
        (RESULTS_DIR / "baseline_step1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    answers_cache = CACHE_DIR / "step1_answers.json"
    answers = _generate_answers_cached(
        items,
        contexts_by_id,
        answers_cache,
        lambda it, ctx: answer_rag_question(it["question"], it["doc_filename"], ctx),
    )

    faith_summary = _score_ragas_or_skip(items, contexts_by_id, answers, CACHE_DIR / "step1_faithfulness.json", skip_ragas)
    report = {"pipeline": "step1_baseline", "retrieval": retrieval_summary, "faithfulness": faith_summary}
    (RESULTS_DIR / "baseline_step1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _extract_one_step2(pdf_path_str: str) -> tuple[str, list[dict], int, int, float]:
    from backend.ingestion import parse_pdf_to_chunks

    t0 = time.time()
    p = Path(pdf_path_str)
    recs, pages = parse_pdf_to_chunks(str(p), doc_filename=p.name)
    table_cnt = sum(1 for r in recs if r.chunk_type == "table")
    return p.name, [r.__dict__ for r in recs], pages, table_cnt, round(time.time() - t0, 2)


def run_step2_upgraded(
    items: list[dict], top_k: int = 5, skip_ragas: bool = False, retrieval_only: bool = False
) -> dict:
    from backend.ingestion import ChunkRecord
    from backend.llm_service import answer_rag_with_citations
    from backend.schemas import MetadataFilter
    from backend.vector_store import HybridVectorStore

    print("\n=== RUNNING STEP 2 UPGRADED (PyMuPDF + Tables + BM25+Dense RRF + CrossEncoder + Filters) ===", flush=True)
    chunks_cache = CACHE_DIR / "step2_chunks.json"

    if chunks_cache.exists():
        raw_list = json.loads(chunks_cache.read_text(encoding="utf-8"))
        all_records = [ChunkRecord(**d) for d in raw_list]
    else:
        pdf_paths = [str(p) for p in sorted(REPORTS_DIR.glob("*.pdf"))]
        all_records = []
        raw_dicts: list[dict] = []
        with ProcessPoolExecutor(max_workers=min(4, len(pdf_paths))) as pool:
            for name, rec_dicts, pages, table_cnt, elapsed in pool.map(_extract_one_step2, pdf_paths):
                print(
                    f"  [Step2 PyMuPDF+Tables] {name}: {pages} pages -> "
                    f"{len(rec_dicts)} chunks ({table_cnt} tables) in {elapsed}s",
                    flush=True,
                )
                raw_dicts.extend(rec_dicts)
                all_records.extend(ChunkRecord(**d) for d in rec_dicts)
        chunks_cache.write_text(json.dumps(raw_dicts), encoding="utf-8")

    emb_mat = _embed_or_load(
        CACHE_DIR / "step2_corpus_emb.npz",
        [r.chunk_text for r in all_records],
        is_query=False,
    )

    store = HybridVectorStore(use_pgvector=False, embedding_provider="local")
    store.add_chunks(all_records, embeddings=emb_mat.tolist())

    contexts_by_id: dict[str, list[str]] = {}
    retrieved_objs_by_id: dict[str, tuple[list, float, bool]] = {}
    records: list[dict] = []

    t_search_start = time.time()
    for item in items:
        q_id = item["id"]
        doc_name = item["doc_filename"]
        flt = MetadataFilter(company=item["company"], fiscal_year=item["fiscal_year"])

        # Filtered Hybrid + Cross-Encoder search (matches production Step 2/3 workflow)
        hits_filtered, conf_f, refused_f = store.search(item["question"], top_k=top_k, filters=flt)
        per_doc_hit = any(
            (h.doc_filename == doc_name and is_chunk_hit(h.chunk_text, item["key_facts"]))
            for h in hits_filtered
        )
        per_doc_merged_hit = is_chunk_hit(
            " ".join(h.chunk_text for h in hits_filtered if h.doc_filename == doc_name),
            item["key_facts"],
        )

        # Unfiltered corpus-wide Hybrid + Cross-Encoder search (measures reranker/BM25 even without filter)
        hits_unfiltered, _, _ = store.search(item["question"], top_k=top_k, filters=None)
        corpus_hit = any(
            (h.doc_filename == doc_name and is_chunk_hit(h.chunk_text, item["key_facts"]))
            for h in hits_unfiltered
        )
        corpus_merged_hit = is_chunk_hit(
            " ".join(h.chunk_text for h in hits_unfiltered if h.doc_filename == doc_name),
            item["key_facts"],
        )

        contexts_by_id[q_id] = [h.chunk_text for h in hits_filtered]
        retrieved_objs_by_id[q_id] = (hits_filtered, conf_f, refused_f)
        records.append(
            {
                "id": q_id,
                "company": item["company"],
                "doc_filename": doc_name,
                "category": item["category"],
                "per_doc_recall_at_5": int(per_doc_hit),
                "per_doc_merged_recall_at_5": int(per_doc_merged_hit),
                "corpus_recall_at_5": int(corpus_hit),
                "corpus_merged_recall_at_5": int(corpus_merged_hit),
                "page_hit": int(item["source_page"] in [h.page_number for h in hits_filtered]),
                "confidence": round(float(conf_f), 4),
                "refused": bool(refused_f),
                "top_pages": [h.page_number for h in hits_filtered],
            }
        )

    search_elapsed = round(time.time() - t_search_start, 2)
    retrieval_summary = _summarize_retrieval(records)
    retrieval_summary["total_search_seconds"] = search_elapsed
    retrieval_summary["false_refusal_rate"] = round(
        sum(1 for r in records if r["refused"]) / len(records), 4
    )

    # Evaluate low-confidence refusal on 10 out-of-scope / unanswerable queries
    refusal_eval = {"total": 0, "refused": 0, "refusal_rate": 0.0}
    if UNANSWERABLE_PATH.exists():
        unans = json.loads(UNANSWERABLE_PATH.read_text(encoding="utf-8"))
        refused_cnt = 0
        for u in unans:
            _, _, u_refused = store.search(
                u["question"],
                top_k=top_k,
                filters=MetadataFilter(company=u["company"]),
            )
            if u_refused:
                refused_cnt += 1
        refusal_eval = {
            "total": len(unans),
            "refused": refused_cnt,
            "refusal_rate": round(refused_cnt / len(unans), 4) if unans else 0.0,
        }

    print(
        f"[Step 2 Retrieval] Filtered Chunk Recall@{top_k}: {retrieval_summary['per_doc_recall_at_5']*100:.1f}% | "
        f"Context Recall@{top_k}: {retrieval_summary['per_doc_merged_recall_at_5']*100:.1f}% | "
        f"Page Recall@{top_k}: {retrieval_summary.get('page_recall_at_5', 0)*100:.1f}% | "
        f"Unfiltered Corpus Context Recall@{top_k}: {retrieval_summary['corpus_merged_recall_at_5']*100:.1f}% | "
        f"Unanswerable Retrieval-Gate Refusal: {refusal_eval['refusal_rate']*100:.1f}%",
        flush=True,
    )

    if retrieval_only:
        report = {
            "pipeline": "step2_hybrid_rerank_tables_filters",
            "retrieval": retrieval_summary,
            "unanswerable_refusal": refusal_eval,
            "faithfulness": {"scored_count": 0, "failed_count": 0, "mean_faithfulness": 0.0, "by_category": {}, "by_company": {}, "scores": {}},
        }
        (RESULTS_DIR / "step2_improved.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    answers_cache = CACHE_DIR / "step2_answers.json"
    answers = _generate_answers_cached(
        items,
        contexts_by_id,
        answers_cache,
        lambda it, _ctx: answer_rag_with_citations(
            it["question"], *retrieved_objs_by_id[it["id"]]
        ).answer,
    )

    faith_summary = _score_ragas_or_skip(items, contexts_by_id, answers, CACHE_DIR / "step2_faithfulness.json", skip_ragas)
    report = {
        "pipeline": "step2_hybrid_rerank_tables_filters",
        "retrieval": retrieval_summary,
        "unanswerable_refusal": refusal_eval,
        "faithfulness": faith_summary,
    }
    (RESULTS_DIR / "step2_improved.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _summarize_retrieval(records: list[dict]) -> dict:
    def _agg(rows: list[dict], key: str) -> float:
        return round(sum(r[key] for r in rows) / len(rows), 4) if rows else 0.0

    by_category = {}
    for cat in sorted({r["category"] for r in records}):
        sub = [r for r in records if r["category"] == cat]
        by_category[cat] = {
            "count": len(sub),
            "per_doc_recall_at_5": _agg(sub, "per_doc_recall_at_5"),
            "per_doc_merged_recall_at_5": _agg(sub, "per_doc_merged_recall_at_5"),
            "corpus_recall_at_5": _agg(sub, "corpus_recall_at_5"),
            "corpus_merged_recall_at_5": _agg(sub, "corpus_merged_recall_at_5"),
        }

    by_company = {}
    for comp in sorted({r["company"] for r in records}):
        sub = [r for r in records if r["company"] == comp]
        by_company[comp] = {
            "count": len(sub),
            "per_doc_recall_at_5": _agg(sub, "per_doc_recall_at_5"),
            "per_doc_merged_recall_at_5": _agg(sub, "per_doc_merged_recall_at_5"),
            "corpus_recall_at_5": _agg(sub, "corpus_recall_at_5"),
            "corpus_merged_recall_at_5": _agg(sub, "corpus_merged_recall_at_5"),
        }

    out = {
        "total_questions": len(records),
        "per_doc_recall_at_5": _agg(records, "per_doc_recall_at_5"),
        "per_doc_merged_recall_at_5": _agg(records, "per_doc_merged_recall_at_5"),
        "corpus_recall_at_5": _agg(records, "corpus_recall_at_5"),
        "corpus_merged_recall_at_5": _agg(records, "corpus_merged_recall_at_5"),
        "by_category": by_category,
        "by_company": by_company,
        "records": records,
    }
    if records and "page_hit" in records[0]:
        out["page_recall_at_5"] = _agg(records, "page_hit")
    return out


def _generate_answers_cached(
    items: list[dict],
    contexts_by_id: dict[str, list[str]],
    cache_file: Path,
    gen_fn,
) -> dict[str, str]:
    answers: dict[str, str] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    )
    for idx, item in enumerate(items, start=1):
        q_id = item["id"]
        if q_id in answers and not answers[q_id].startswith("⚠️"):
            continue
        for attempt in range(4):
            ans = gen_fn(item, contexts_by_id[q_id])
            if not ans.startswith("⚠️") and not ans.startswith("Error:"):
                answers[q_id] = ans
                break
            wait_s = 4 * (attempt + 1)
            print(f"  [Answer retry {attempt+1}/3 for {q_id}]: waiting {wait_s}s", flush=True)
            time.sleep(wait_s)
        else:
            answers[q_id] = ans

        if idx % 10 == 0 or idx == len(items):
            cache_file.write_text(json.dumps(answers, indent=2), encoding="utf-8")
            print(f"  Answers cached ({cache_file.name}): {len(answers)}/{len(items)}", flush=True)
        time.sleep(0.35)

    cache_file.write_text(json.dumps(answers, indent=2), encoding="utf-8")
    return answers


async def _score_faithfulness_async(
    items: list[dict],
    contexts_by_id: dict[str, list[str]],
    answers_by_id: dict[str, str],
    cache_file: Path,
    concurrency: int = 2,
) -> dict[str, float | None]:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    scores: dict[str, float | None] = (
        json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    )
    api_key = os.environ["GEMINI_API_KEY"]
    eval_model = os.environ.get("RAGAS_EVAL_MODEL", "gemini-2.5-flash")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    llm = llm_factory(eval_model, client=client)
    metric = Faithfulness(llm=llm)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    async def _score_one(item: dict) -> None:
        q_id = item["id"]
        if q_id in scores and scores[q_id] is not None:
            return
        async with sem:
            for attempt in range(4):
                try:
                    res = await metric.ascore(
                        user_input=item["question"],
                        response=answers_by_id[q_id],
                        retrieved_contexts=contexts_by_id[q_id],
                    )
                    val = float(res.value)
                    async with lock:
                        scores[q_id] = round(val, 4)
                        if len(scores) % 10 == 0:
                            cache_file.write_text(json.dumps(scores, indent=2), encoding="utf-8")
                            print(f"  RAGAS Faithfulness ({cache_file.name}): {len(scores)}/{len(items)}", flush=True)
                    await asyncio.sleep(0.5)
                    return
                except Exception as exc:
                    if attempt == 3:
                        print(f"  [RAGAS failed for {q_id}]: {exc}", flush=True)
                        async with lock:
                            scores[q_id] = None
                        return
                    await asyncio.sleep(3 * (attempt + 1))

    await asyncio.gather(*(_score_one(it) for it in items))
    cache_file.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def _score_ragas_or_skip(
    items: list[dict],
    contexts_by_id: dict[str, list[str]],
    answers: dict[str, str],
    cache_file: Path,
    skip_ragas: bool,
) -> dict:
    if skip_ragas:
        scores = {it["id"]: None for it in items}
    else:
        scores = asyncio.run(_score_faithfulness_async(items, contexts_by_id, answers, cache_file))

    valid = [v for v in scores.values() if v is not None]
    by_cat: dict[str, list[float]] = {}
    by_comp: dict[str, list[float]] = {}
    for item in items:
        val = scores.get(item["id"])
        if val is not None:
            by_cat.setdefault(item["category"], []).append(val)
            by_comp.setdefault(item["company"], []).append(val)

    return {
        "scored_count": len(valid),
        "failed_count": len(items) - len(valid),
        "mean_faithfulness": round(sum(valid) / len(valid), 4) if valid else 0.0,
        "by_category": {
            k: {"count": len(v), "mean_faithfulness": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_cat.items())
        },
        "by_company": {
            k: {"count": len(v), "mean_faithfulness": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_comp.items())
        },
        "scores": scores,
    }


def write_comparison_markdown(step1: dict | None, step2: dict | None, out_path: Path) -> None:
    lines = ["# FinSight AI Evaluation Results (100-Question Annual Report Benchmark)", ""]
    if step1 and step2:
        r1, r2 = step1["retrieval"], step2["retrieval"]
        f1, f2 = step1["faithfulness"], step2["faithfulness"]
        lines.extend(
            [
                "| Metric | Step 1 Baseline (`pypdf` + Dense) | Step 2 Upgraded (Tables + Hybrid BM25 + Cross-Encoder + Filters) |",
                "|---|---:|---:|",
                f"| Per-Doc / Filtered Chunk Recall@5 | {r1['per_doc_recall_at_5']*100:.1f}% | **{r2['per_doc_recall_at_5']*100:.1f}%** |",
                f"| Per-Doc / Filtered Top-5 Context Recall@5 | {r1['per_doc_merged_recall_at_5']*100:.1f}% | **{r2['per_doc_merged_recall_at_5']*100:.1f}%** |",
                f"| Source Page Recall@5 | N/A (no page metadata) | **{r2.get('page_recall_at_5', 0)*100:.1f}%** |",
                f"| Corpus-Wide Unfiltered Context Recall@5 | {r1['corpus_merged_recall_at_5']*100:.1f}% | **{r2['corpus_merged_recall_at_5']*100:.1f}%** |",
                f"| RAGAS Answer Faithfulness | {f1['mean_faithfulness']*100:.1f}% ({f1['scored_count']} scored) | **{f2['mean_faithfulness']*100:.1f}%** ({f2['scored_count']} scored) |",
                f"| Out-of-Scope Refusal Rate | N/A | **{step2['unanswerable_refusal']['refusal_rate']*100:.1f}%** ({step2['unanswerable_refusal']['refused']}/{step2['unanswerable_refusal']['total']}) |",
                "",
                "## Category Recall@5 Breakdown",
                "",
                "| Category | Step 1 Per-Doc | Step 2 Filtered | Step 1 Corpus | Step 2 Corpus |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cat in r1["by_category"]:
            c1 = r1["by_category"][cat]
            c2 = r2["by_category"][cat]
            lines.append(
                f"| `{cat}` | {c1['per_doc_recall_at_5']*100:.1f}% | **{c2['per_doc_recall_at_5']*100:.1f}%** | "
                f"{c1['corpus_recall_at_5']*100:.1f}% | **{c2['corpus_recall_at_5']*100:.1f}%** |"
            )
    elif step1:
        r1 = step1["retrieval"]
        lines.append(f"- Step 1 Per-Doc Recall@5: **{r1['per_doc_recall_at_5']*100:.1f}%**")
        lines.append(f"- Step 1 Corpus-Wide Recall@5: **{r1['corpus_recall_at_5']*100:.1f}%**")
        lines.append(f"- Step 1 RAGAS Faithfulness: **{step1['faithfulness']['mean_faithfulness']*100:.1f}%**")
    elif step2:
        r2 = step2["retrieval"]
        lines.append(f"- Step 2 Filtered Recall@5: **{r2['per_doc_recall_at_5']*100:.1f}%**")
        lines.append(f"- Step 2 Corpus-Wide Recall@5: **{r2['corpus_recall_at_5']*100:.1f}%**")
        lines.append(f"- Step 2 RAGAS Faithfulness: **{step2['faithfulness']['mean_faithfulness']*100:.1f}%**")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FinSight AI Step 1 & Step 2 evaluations.")
    parser.add_argument("--mode", choices=["step1", "step2", "both"], default="both")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    step1_report = None
    step2_report = None
    if args.mode in ("step1", "both"):
        step1_report = run_step1_baseline(
            items, top_k=args.top_k, skip_ragas=args.skip_ragas, retrieval_only=args.retrieval_only
        )
    if args.mode in ("step2", "both"):
        step2_report = run_step2_upgraded(
            items, top_k=args.top_k, skip_ragas=args.skip_ragas, retrieval_only=args.retrieval_only
        )

    write_comparison_markdown(step1_report, step2_report, RESULTS_DIR / "comparison_report.md")
    print(f"\nSaved comparison report to {RESULTS_DIR / 'comparison_report.md'}")


if __name__ == "__main__":
    main()
