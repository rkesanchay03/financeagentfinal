# FinSight AI — Complete Interview Guide

> How to explain the project from first principles, then defend every design decision.
> Everything below is grounded in the actual code in this repo.

---

## 0. How to use this guide

Read sections 1–4 first: that is the story you tell in the first two minutes.
Then learn section 5 (equity) and section 6 (RAG) as two separate walkthroughs.
Then memorise section 8 (the numbers) — interviewers probe metrics hardest.
Section 13 is a question bank. Section 11 is your whiteboard script.

If you only have 10 minutes before the interview, read sections 1, 3, 8, 11, and 13.

---

## 1. The 30-second answer (say this almost verbatim)

> "FinSight AI is a financial research assistant with two evidence pipelines behind one
> chat interface. The **equity pipeline** answers questions about live NSE/BSE stocks:
> it resolves a company name to a ticker, pulls quote, ratio, analyst and news data
> from yfinance through a cache-and-retry layer, and has Gemini write a table-first
> report grounded strictly in that JSON. The **document pipeline** is a hybrid RAG
> system over annual reports: PyMuPDF extracts prose and preserves financial tables
> as Markdown, chunks are tagged with company, year, section and page, then BM25 and
> dense embeddings are fused with Reciprocal Rank Fusion, a cross-encoder reranks the
> top 50 down to 5, and answers carry inline page citations or are refused before the
> LLM is called if retrieval confidence is too low. A semantic router sends each query
> to the right pipeline, with a zero-cost fast path for explicit tickers."

That is ~140 words. Practise it until it is smooth.

---

## 2. The problem: why two pipelines at all?

Equity research has two completely different data shapes:

| | Structured market data | Unstructured filings |
|---|---|---|
| Example | price, P/E, ROE, 52-week range, analyst target | MD&A commentary, risk factors, footnotes, segment tables |
| Source | yfinance / exchange feed | 100–600 page PDF annual reports |
| Shape | typed JSON, small, changes every few seconds | free text + tables, huge, static |
| Failure mode | stale or missing numbers | hallucination, mangled tables, wrong page |
| Right tool | deterministic fetch + grounded generation | retrieval + grounded generation |

Trying to answer "What is TCS trading at?" with RAG is silly — the price is not in a
PDF. Trying to answer "What did management say about margin compression?" with a quote
API is impossible. So the app routes to the correct evidence source.

**The unifying idea:** the LLM is never the source of truth. It is always downstream of
evidence — either a structured JSON snapshot or retrieved document chunks. That single
principle explains the router, the strict prompts, the citations and the refusal gate.

---

## 3. System map

```
                         Streamlit UI (app.py)
                                  |
                   Is a document loaded in session state?
                        /                         \
                      NO                          YES
                       |                            |
              SemanticRouter                  Hybrid RAG
        (backend/llm_service.py)        (backend/vector_store.py)
             /      |       \                    |
     new_report  follow_up  general        search(query, top_k=5, filters)
        |           |          |                 |
  resolve_symbol  cached     Gemini         BM25 + dense -> RRF
        |          JSON       general       -> cross-encoder -> top 5
  yfinance fetch   answer     answer            |
  (cache/retry)                          confidence < 2.2 ?
        |                                  /          \
  Gemini report                     refuse (no LLM)   answer + citations
        |                                             |
  metric cards + Plotly candlestick          Markdown + citation expander
```

Two important behaviours to state clearly:

1. **Document mode wins.** If `st.session_state.rag_store` exists, every prompt goes to
   RAG. The user clicks "Clear" to return to equity mode. This avoids ambiguous routing
   when the user is clearly reading a filing.
2. **The two pipelines share infrastructure**: the same embedding/cache module, the same
   Gemini client with retries, the same Pydantic schemas, the same chat renderer.

---

## 4. Request lifecycle (the decision tree)

```
User types a prompt
  |
  +-- rag_store or rag_backend_active? --YES--> RAG search -> answer/refuse -> citations
  |
  +-- NO --> classify_intent(prompt, stock_context)
               |
               +-- explicit .NS/.BSE/.BO ----------> new_report (string check, no model)
               +-- embedding nearest example ------> new_report | follow_up | general_query
               |
               +-- new_report ---> resolve_symbol -> fetch_detailed_stock_data
               |                   -> generate_report -> cards + candlestick
               +-- follow_up ----> generate_follow_up_answer(stored JSON)
               +-- general ------> answer_general_question
```

Session state that matters: `messages`, `stock_context` (last fetched JSON),
`rag_store` (in-memory hybrid index), `rag_filename`, `rag_chunks`, sidebar filters
(`flt_company`, `flt_year`, `flt_section`), and `search_history`.

---

## 5. Equity pipeline — stage by stage

### 5.1 Intent routing
File: `backend/llm_service.py` → `SemanticRouter`

- **Fast path first:** `query.strip().upper()` ends with `.NS`, `.BSE` or `.BO` →
  return `"new_report"` immediately. No embedding, no LLM, no network. This is the
  "ticker fast-path" claim; it is a pure string check.
- **Otherwise:** embed the query once, compute cosine similarity against 36 labelled
  example phrases (12 `new_report`, 8 `follow_up`, 16 `general_query`).
- Example matrix is built once and cached in RAM (singleton).
- `follow_up` candidates are skipped if `stock_context` is empty.
- Best score below `0.55` → fall back to `general_query`.
- Why not ask the LLM to classify? A generation call costs hundreds of tokens and
  hundreds of ms; one embedding is one cheap forward pass. Routing is a closed-set
  problem, so nearest-example works.

### 5.2 Symbol resolution
File: `backend/stock_service.py` → `resolve_symbol`

Layered, deterministic, no network:
1. Explicit suffix → pass through (`INFY.NS`, `RELIANCE.BO`).
2. Two-word combo lookup (`HDFC BANK` → `HDFCBANK.NS`, `TATA MOTORS` → `TATAMOTORS.NS`).
3. Single-word lookup in a ~70-entry map (`TCS` → `TCS.NS`, `AIRTEL` → `BHARTIARTL.NS`).
4. Strip conversational noise ("tell me about", "stock price", "analyze", ...).
5. No-space lookup (`HDFCBANK`).
6. Fallback: single token ≤12 chars → append `.NS`; else return cleaned text.

Why a static map? Indian naming is messy (`M&M`, `L&T`, `Bajaj Auto` vs `BAJAJ-AUTO`)
and a dictionary is instant, explainable and free. The fallback handles tickers not in
the map.

### 5.3 Data acquisition
File: `backend/stock_service.py`

- Cache key `stock:detail:{SYMBOL}`, TTL 600 s (Redis if configured, else in-memory).
- `_run_with_timeout` wraps blocking yfinance I/O in a one-worker `ThreadPoolExecutor`
  and calls `future.result(timeout=20s)` so a hung socket cannot hang the UI.
- `_fetch_stock_uncached` is wrapped in `tenacity`: 3 attempts, exponential backoff
  1–6 s, retrying `TimeoutError`, `ConnectionError`, `OSError`, `RuntimeError`.
- Payload validation: if there is no `currentPrice`, no `regularMarketPrice` and no
  `longName`, raise `ValueError` rather than passing junk downstream.
- Extract four groups: `profile`, `quote`, `financialRatios`, `analystRatings`, plus up
  to 5 news items. Return `fetchTimestamp` too.
- History is a separate cached call (`stock:history:{SYMBOL}:{period}`) returning OHLCV
  records; the UI computes SMA20, SMA50 and volume colours.

Why this matters: yfinance is an unofficial scraper. It times out, rate-limits and
occasionally returns empty dicts. The retry + timeout + cache triple is the difference
between a demo and something that survives a live interview.

### 5.4 Report generation
File: `backend/llm_service.py` → `generate_report`

- Serialise the fetched dict to JSON and put it in the prompt.
- System instruction: senior equity analyst, table-first, use only the JSON, `N/A` for
  missing fields.
- Gemini 2.5 Flash via REST, `system_instruction`, 20 s timeout.
- `_post_gemini` retries 429/503 with tenacity; after exhaustion, falls back to
  `gemini-1.5-flash`.
- Return `(report_text, data)`.

**Key grounding point:** the metric cards at the top of the chat are rendered from the
same `data` dict, not parsed out of the LLM's prose. So the numbers on the cards are
deterministic even if the prose is imperfect.

### 5.5 Rendering
File: `app.py`

- `build_metrics_html` formats price, change, 52-week high/low, P/E, forward P/E, ROE,
  market cap, analyst recommendation and mean target into cards.
- `create_candlestick_chart` builds a Plotly candlestick with SMA20/SMA50 overlays and
  volume bars on a secondary axis.
- `stock_context` is stored in session state so follow-ups ("what about its debt?") can
  reuse the JSON instead of refetching.

### 5.6 Follow-ups and general questions

- `generate_follow_up_answer`: same JSON, new question, strict "use only the reference
  data" instruction.
- `answer_general_question`: no retrieval, just a finance-expert system prompt. This is
  the only path where the model is allowed to use its own knowledge.

---

## 6. RAG pipeline — stage by stage

### 6.0 What RAG is, in one paragraph

Retrieval-Augmented Generation means: before you ask the LLM to answer, you search a
corpus for passages that contain the evidence, put those passages in the prompt, and
tell the model to answer only from them. It converts an open-book hallucination problem
into a retrieval problem. The quality of the answer is capped by the quality of
retrieval — which is why most of this project's engineering is in ingestion and search,
not prompting.

### 6.1 Ingestion and table extraction
File: `backend/ingestion.py` → `parse_pdf_to_chunks`

Per page:
1. `page.get_text("text")` via PyMuPDF (`fitz`).
2. `clean_extracted_text`: NFKC-normalise ligatures (ﬁ → fi), join hyphenated line
   breaks, collapse runs of spaces and blank lines.
3. `detect_section(page_text)`: keyword rules map the page to one of 8 sections
   (Financial Highlights, P&L, Balance Sheet & Equity, Cash Flows, Segment Performance,
   Risk & Governance, ESG, Subsidiaries) or "General".
4. `chunk_page_text`: 1000 characters with 200 overlap, boundary-aware — search
   backwards for `. `, `? `, `! `, newline or space, but only after the midpoint, so
   chunks do not become tiny.
5. Table extraction:
   - `_looks_tabular` is a fast gate: at least 10 numeric tokens, at most 450 vector
     drawings, at least 5 lines containing 3+ digits. This skips prose and infographic
     pages before the expensive detector runs.
   - `page.find_tables()` (PyMuPDF's C-backed detector) extracts cells.
   - `_rows_to_markdown_table` pads ragged rows, escapes `|`, emits a header row and a
     `---` separator. Minimum 40 chars.
   - `_split_large_table_markdown` splits tables over 1800 chars by rows and **repeats
     the header in every piece**, so no chunk is a headerless wall of numbers.
   - Each table chunk is prefixed with `[Table | Company FY | Section | Page N]`.
6. Emit `ChunkRecord(doc_filename, company, fiscal_year, section, page_number,
   chunk_index, chunk_type, chunk_text)`.

Why Markdown tables? Naive PDF text extraction reads a table row-by-row across the page,
so "Revenue 10,71,174" can end up far from "FY25". Markdown keeps the header and the
row alignment, and LLMs are very good at reading Markdown. The table prefix makes the
chunk self-describing even when retrieved alone.

Company/year inference: a small map handles the four benchmark filings
(`RIL_AR_2025.pdf` → Reliance Industries / FY25, etc.); otherwise use upload metadata or
the filename; unknown year becomes "Unknown".

### 6.2 Embeddings
File: `backend/embeddings.py`

- Default provider `local`: `BAAI/bge-small-en-v1.5`, 384-dimensional, SentenceTransformer,
  CUDA if available, `normalize_embeddings=True`, batch 64.
- Alternative provider `gemini`: `models/gemini-embedding-2`, batched 100 per REST call.
- BGE query instruction: when `is_query=True` and the model is BGE, prepend
  "Represent this sentence for searching relevant passages: ".
- Cache every vector by `sha256(text)` under `emb:{provider}:{model}:{hash}`, TTL 7 days.
- Vectors are L2-normalised, so dot product = cosine similarity.

Why local by default? No per-token cost, no network dependency, works offline, and a
384-dim model is fast enough on CPU. Gemini embeddings are available when you want a
stronger hosted model.

### 6.3 Indexing
File: `backend/vector_store.py` → `HybridVectorStore.add_chunks`

- Dense side: stack all normalised vectors into one `float32` NumPy matrix.
- Sparse side: tokenise every chunk and build `BM25Okapi` over the token lists.
- The BM25 tokenizer is finance-aware:
  - NFKC + lowercase,
  - remove commas **between digits**, so Indian grouping `10,71,174` → `1071174`,
  - keep internal `.`, `/`, `-` and a trailing `%`, so `CBM-2001/1`, `115BAA` and
    `25.17%` survive as single tokens.
- A pgvector schema/query path exists (`cosine_distance`, metadata `WHERE` clauses), but
  the current constructor forces `_use_pgvector = False`; production runs in memory.
  Say "pgvector-ready" rather than "running pgvector".

### 6.4 Retrieval
File: `backend/vector_store.py` → `search`

1. **Embed the query** once.
2. **Metadata pre-filter.** `_matches_filter` compares company, fiscal year, section and
   doc filename case-insensitively; only eligible indices enter the search. This stops
   FY24 numbers leaking into an FY25 question and stops two companies' figures mixing.
3. **Dense top-50.** `sub_matrix @ q_vec` → cosine, take 50.
4. **BM25 top-50.** `BM25Okapi.get_scores(q_tokens)`, take 50, drop non-positive scores.
5. **Reciprocal Rank Fusion.** For each candidate:
   `RRF(d) = Σ_r 1 / (k + rank_r(d))`, with `k = 60`.
   A document ranked #1 by dense and #5 by BM25 scores `1/61 + 1/65 ≈ 0.0318`; a
   document ranked #1 by only one retriever scores `1/61 ≈ 0.0164`. Consensus wins.
6. **Cross-encoder rerank.** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores all 50
   `(query, chunk)` pairs jointly, sort by logit, keep top 5.
7. **Confidence gate.** `confidence = top-1 rerank logit`; refuse if
   `confidence < 2.2` (`min_rerank_score`). Without the reranker, confidence is the top
   RRF score and the floor is `0.008`.
8. Return `(results, confidence, refused)`.

Why hybrid? Dense embeddings capture meaning but blur rare literals; BM25 nails exact
numbers and codes but misses paraphrase. Annual-report questions are full of both.
Why RRF? Cosine is bounded and BM25 is unbounded, so a weighted sum needs calibration.
Rank fusion only needs ranks and one constant, and it is robust when one retriever is
confident and the other is not.
Why two-stage? A bi-encoder embeds query and document separately, so it can precompute
the corpus but never sees them together. A cross-encoder reads the pair jointly and is
much more accurate, but it cannot precompute and costs one forward pass per pair. So:
cheap recall on 50, expensive precision on 50 → 5.

### 6.5 Answer generation and citations
File: `backend/llm_service.py` → `answer_rag_with_citations`

- Build a `Citation` for every retrieved chunk: filename, company, year, section, page,
  score, 280-char excerpt.
- If `refused` or no chunks: return a deterministic refusal answer **without calling
  Gemini**, with a reason ("Low retrieval confidence (x.xxx)" or "No matching document
  chunks found for the active filters"). This is the pre-LLM guardrail.
- Otherwise format each chunk as:
  `[Extract i | File: ... | Company: ... | Year: ... | Section: ... | Page N]` + text.
- Prompt rules: use only these extracts; cite `[doc_filename, p. X]` for every factual
  claim; if evidence is insufficient, reply with the exact sentence
  "The indexed annual reports do not contain enough information to answer this question."
- Detect that sentence in the output and mark `refused=True` — a second, generation-time
  abstention layer.
- The UI renders a "Sources & Page Citations" expander with file, page, section, score
  and excerpt.

Why inline citations? They make the answer auditable. A reviewer can open page X and
verify the number. It also constrains the model: it is harder to invent a figure when
you must attach a real page to it.

---

## 7. The semantic router in detail

File: `backend/llm_service.py` → `SemanticRouter`

Three intents:

| Intent | Meaning | Action |
|---|---|---|
| `new_report` | user wants a stock report | resolve ticker, fetch data, generate report |
| `follow_up` | question about the stock already discussed | reuse cached JSON |
| `general_query` | finance concept, greeting, chit-chat | plain Gemini answer |

Decision order:
1. Explicit ticker suffix → `new_report` (no model call).
2. Embed query; cosine against all example phrases; pick argmax.
3. Ignore `follow_up` examples when `stock_context` is empty.
4. If best score < 0.55 → `general_query`.

Cost story: an LLM classifier would add a generation call to every message. The router
adds at most one embedding (already cached) and sometimes zero network calls. That is
the "eliminate token costs and reduce latency" claim — be precise: the ticker path is
zero-cost; the natural-language path is one cheap embedding, not zero.

---

## 8. The benchmark — know these numbers cold

### 8.1 Setup

- 100 verified Q&A pairs across 4 Indian annual reports, 1,376 pages total:
  RIL FY25 (146), Airtel FY25 (257), HDFC Bank FY25 (590), Infosys FY26 (383).
- Each item has: question, ground-truth answer, evidence text, `key_facts` (the exact
  numbers/codes that must be present), `source_page`, company, year, category.
- Categories: `table_numeric`, `exact_entity_or_code`, `multi_detail`, `narrative`.
- Baseline: `pypdf` extraction + same 1000/200 chunking + dense-only cosine, top-5,
  no metadata, no page numbers, no reranker, no refusal.
- Upgraded: PyMuPDF + Markdown tables + BM25/dense RRF + cross-encoder + metadata
  filters + page metadata + refusal gate.

### 8.2 Metric definitions (this is where candidates get caught)

`is_chunk_hit(chunk, key_facts)` = normalise both, then check that **every** key fact
appears in the chunk. Commas inside numbers are stripped on both sides, so
`10,71,174` matches `1071174`.

- **Single-Chunk Recall@5** = fraction of questions where at least one of the top-5
  individual chunks contains all key facts. Strict: one chunk must carry everything.
- **Top-5 Context Recall@5** = fraction where the *concatenation* of the top-5 chunks
  contains all key facts. Looser: evidence may be split across chunks. This is the 68%
  headline.
- **Source-Page Recall@5** = fraction where the ground-truth `source_page` is among the
  pages of the top-5 hits. 86%. This measures whether the citation points the user to
  the right page.
- **Out-of-scope refusal** = on 10 deliberately unanswerable questions (future prices,
  private PAN, fictional mergers, wrong-industry metrics), how many were refused by the
  retrieval gate before any LLM call. 6/10 = 60%.

### 8.3 Results

| Metric | Baseline | Upgraded |
|---|---:|---:|
| Single-Chunk Recall@5 | 45.0% | **54.0%** |
| Top-5 Context Recall@5 | 54.0% | **68.0%** |
| Source-Page Recall@5 | N/A | **86.0%** |
| `table_numeric` Recall@5 | 34.0% | **51.1%** |
| `exact_entity_or_code` Recall@5 | 56.5% | **69.6%** |
| `multi_detail` Recall@5 | 30.0% | 20.0% |
| `narrative` Recall@5 | 65.0% | 60.0% |
| Pre-LLM refusal (10 unanswerable) | N/A | **60.0%** |

### 8.4 How to talk about the regressions

Do not hide them — use them.

> "The gain is concentrated exactly where the design targets it: numeric tables
> 34 → 51.1 and exact codes/entities 56.5 → 69.6. Two categories regressed:
> multi-detail 30 → 20 and narrative 65 → 60. My read is that the cross-encoder
> favours chunks that look lexically dense with the question's terms, which can hurt
> questions whose evidence is spread across several narrative chunks. That is the next
> thing I would fix — either category-aware thresholds, or retrieving a slightly larger
> top-k for multi-detail questions."

This signals measurement honesty and diagnostic thinking, which is worth more than a
clean-looking table.

### 8.5 Nuances to be ready for

- **"68% sounds low."** It is strict exact-fact retrieval over 1,376 pages: every key
  fact must be present in the top 5. Single-chunk is 54%, page recall is 86%, and the
  baseline was 54/45. The delta (+14/+9 points) is the point.
- **"Did metadata filters leak the answer?"** No. Company and year are metadata the user
  supplies in the sidebar; the harness passes the same metadata. The unfiltered
  corpus-wide number is also 68%, so filtering is not inflating the headline.
- **"Why is RAGAS faithfulness 0%?"** It isn't — it was not scored in the retrieval-only
  run (`scored_count: 0`). Do not quote 0% as a result. Say "the reported run is
  retrieval-only; generation faithfulness was not part of that run."
- **"Is the refusal gate safe?"** 60% pre-LLM catch rate means 4/10 still reach the
  model, where the strict prompt is the second layer. I would tune the threshold per
  query type and add a verifier before claiming production safety.

---

## 9. Design decisions and tradeoffs (the "why" table)

| Decision | Why | Cost / tradeoff |
|---|---|---|
| Two pipelines instead of one | Structured and unstructured evidence need different retrieval | Two code paths to maintain |
| Static ticker map + heuristics | Instant, free, explainable for Indian naming | New tickers need map updates; fallback may guess wrong |
| yfinance | Free, no key, decent NSE/BSE coverage | Unofficial, can time out or change schema → retries, timeouts, cache |
| Local BGE embeddings | Zero marginal cost, private, offline | Weaker than a large hosted model on hard semantics |
| Hybrid BM25 + dense | Exact numbers/codes + semantic paraphrase | Two indexes, more code, fusion tuning |
| RRF instead of weighted sum | Rank-based, no score calibration, robust | Ignores score magnitude |
| Top-50 → cross-encoder → top-5 | Precision of a joint model at a bounded cost | 50 forward passes per query |
| Markdown table chunks | Preserves headers/rows; LLM-readable | Detector misses borderless tables; splitting can break wide rows |
| Metadata on every chunk | Filtering, citations, debuggability | Section detection is page-level and coarse |
| Pre-LLM refusal gate | Saves cost and prevents confident nonsense | Fixed logit threshold can false-refuse |
| Inline citations | Auditability, trust, constraint on the model | Prompt is longer; model can still mis-cite |
| Redis with in-memory fallback | Works locally with zero infra, scales with Redis | In-memory cache is per-process |
| Streamlit | Fast to build a polished demo | Whole index lives in session state; not multi-tenant |

---

## 10. Failure modes and honest caveats

Know these so you are never caught out:

1. **No FastAPI app in this snapshot.** `app.py` can call `BACKEND_URL` endpoints, but
   the shipped demo runs the engine in-process (`BACKEND_URL` empty). Say "the UI has an
   optional thin-client mode" — do not claim a deployed microservice.
2. **pgvector is scaffolded, not active.** `HybridVectorStore.__init__` force-sets
   `_use_pgvector = False`. Say "pgvector-ready schema and query path; current build is
   in-memory".
3. **Table extraction depends on detectable tables.** Borderless or image-based tables
   may be missed. `pdfplumber` fallback exists as a function but is not wired into the
   main parse loop. Mitigation: table chunks are extra; prose chunks still cover the
   page.
4. **Section detection is page-level keyword matching.** A page with mixed content gets
   one label. It is good enough for filtering, not a document-structure parser.
5. **The reranker threshold is model-specific.** 2.2 is a logit, calibrated for
   `ms-marco-MiniLM-L-6-v2`; swapping the model requires recalibration.
6. **Refusal is not perfect.** 6/10 pre-LLM; the rest rely on prompt-level abstention.
7. **Document mode overrides equity mode.** If a PDF is loaded, "TCS price" goes to RAG.
   That is a deliberate simplicity choice; a smarter router could check both.
8. **The index is per Streamlit session.** Large reports re-index on a new session;
   Streamlit Cloud memory is finite. Production would move ingestion to a job queue and
   the index to Postgres/pgvector.
9. **Eval is retrieval-only in the reported numbers.** Generation faithfulness, latency
   percentiles and answer correctness are not in the headline table.
10. **The 100-question set is small and hand-verified.** Confidence intervals are wide;
    treat 68% as a point estimate, not a precise population parameter.

---

## 11. Whiteboard script (draw this while talking)

1. Draw a box "Streamlit chat".
2. Draw a diamond "document loaded?".
3. Left branch: "Router" → three arrows: new report / follow-up / general.
4. Under new report: "resolve ticker → yfinance (cache + retry) → JSON → Gemini →
   tables + chart".
5. Right branch: "PDF → PyMuPDF → text chunks + Markdown table chunks → metadata
   (company, year, section, page)".
6. Arrow down: "embed → BM25 top-50 + dense top-50 → RRF (k=60) → cross-encoder top-5".
7. Diamond: "confidence ≥ 2.2?" → No: "refuse, no LLM". Yes: "Gemini + citations".
8. Circle the two guardrails: "retrieval gate" and "strict prompt".
9. Point at the metadata tags: "this is what makes citations and filters possible".

Say: "The LLM is the last mile, not the source of truth."

---

## 12. Demo script (90 seconds)

1. Ask `TCS` → show the report, metric cards, candlestick, SMA lines.
2. Ask `what about its debt?` → show follow-up reusing context, no refetch.
3. Ask `what is a P/E ratio?` → show general answer.
4. Upload `RIL_AR_2025.pdf` → show "N chunks indexed (Hybrid + Rerank)".
5. Set company filter to Reliance, FY25.
6. Ask "What were Reliance's consolidated revenue, EBITDA and PAT in FY25?" → show the
   answer with `[RIL_AR_2025.pdf, p. 5]` citations and the sources expander.
7. Ask "What is Reliance's share price on 31 Dec 2028?" → show the refusal.
8. Say: "That refusal happened before the LLM call — the retrieval confidence was below
   the calibrated threshold."

If the demo environment is slow, pre-index the PDF before the call.

---

## 13. Interview question bank

### Fundamentals

**Q1. What is RAG and why did you use it?**
RAG retrieves evidence from a corpus and puts it in the prompt so the model answers from
documents rather than memory. Annual reports are private, long and numeric; the model
cannot know them and must not invent them. RAG also gives citations, which is essential
for financial research.

**Q2. Why hybrid retrieval instead of just embeddings?**
Embeddings capture meaning but blur exact literals. A question about "CBM-2001/1" or
"₹10,71,174 crore" needs exact token matching, which BM25 provides. Conversely, "margin
pressure" vs "profitability squeeze" needs semantics, which dense provides. The
categories confirm it: numeric tables jumped from 34% to 51.1%.

**Q3. Explain RRF.**
`score(d) = Σ 1/(k + rank_r(d))` over retrievers, `k=60`. It uses ranks, not raw scores,
so cosine and BM25 never need to be on the same scale. A document endorsed by both
retrievers outranks one endorsed by only one. `k` dampens the advantage of top ranks.

**Q4. Bi-encoder vs cross-encoder?**
A bi-encoder embeds query and document independently, so document vectors can be
precomputed — fast, scalable, coarse. A cross-encoder feeds the pair jointly through
attention — accurate, but one forward pass per pair and nothing can be precomputed. So
use the bi-encoder for recall (50 candidates) and the cross-encoder for precision
(50 → 5).

**Q5. Why 1000 characters with 200 overlap?**
Large enough to hold a coherent paragraph or a small table row group; small enough that
five chunks fit comfortably in the prompt. Overlap preserves sentences that straddle a
boundary. The splitter prefers sentence/line boundaries after the midpoint, so chunks
rarely end mid-thought.

**Q6. How do you stop tables from being mangled?**
Detect tabular pages with a cheap heuristic, extract cells with PyMuPDF's table finder,
render them as Markdown with a header and separator, split oversized tables by rows while
repeating the header, and prefix each table chunk with company/year/section/page. This
keeps row labels aligned with numbers and gives the LLM a readable structure.

**Q7. Are the citations verified?**
They are grounded: the prompt only contains chunks with page metadata, and the model is
instructed to cite `[file, p. X]` for each claim. The UI shows the retrieved chunks and
their scores. They are not externally verified against the PDF at answer time — the
validation script checks the benchmark's ground-truth pages offline. A next step would be
to post-verify each cited page contains the quoted number.

### Metrics

**Q8. What exactly is Recall@5 here?**
Two variants. Single-chunk: at least one of the top 5 chunks contains all key facts.
Context: the concatenation of the top 5 contains all key facts. Both are exact-fact
checks after normalisation, not semantic similarity. Context recall is the headline 68%;
single-chunk is the stricter 54%.

**Q9. Why is source-page recall higher than context recall?**
A page can be retrieved without the specific chunk containing every key fact — especially
when a table spans chunks. 86% means the citation usually lands on the right page even
when the exact fact is split or partially missed.

**Q10. How did you calibrate the 2.2 threshold?**
By inspecting the cross-encoder logit distribution on answerable vs out-of-scope queries
and choosing a floor that catches a meaningful share of unanswerable questions without
destroying answerable recall. I report both the refusal rate and the false-refusal rate
so the tradeoff is visible. It is model-specific and would need recalibration if the
reranker changes.

**Q11. Why did multi-detail and narrative regress?**
Likely the cross-encoder's preference for chunks that lexically overlap the question,
which can crowd out complementary narrative chunks when evidence is spread out. A
category-aware top-k or a diversity-aware rerank (MMR) is the fix I would try next.

**Q12. Could the metadata filter leak the ground truth?**
The filter uses company and year, which are user-facing sidebar inputs and legitimate
metadata scoping, not answer labels. The unfiltered corpus-wide result is also 68%, so
the headline is not an artefact of filtering.

### Engineering

**Q13. What happens if yfinance fails?**
Three layers: a 20-second thread-pool timeout so the UI never hangs, tenacity
exponential-backoff retries (3 attempts) for transient errors, and a 10-minute TTL cache
for repeat queries. If all fail, the UI shows a friendly error and clears
`stock_context`.

**Q14. How do you handle Gemini 429/503?**
`_post_gemini` raises a typed `RetryableGeminiError`; tenacity retries with exponential
backoff; after exhaustion the caller retries the same payload against
`gemini-1.5-flash`. Timeouts and connection errors are also retried.

**Q15. How would you scale this to 10,000 PDFs?**
Move ingestion to an async job queue; store chunks and vectors in Postgres + pgvector
with an HNSW index; keep BM25 in Postgres full-text or OpenSearch; batch embeddings;
serve the reranker on GPU or a dedicated service; cache aggressively; shard by company.
The retrieval interface already isolates this behind `HybridVectorStore.search`.

**Q16. Why not LangChain or LlamaIndex?**
The pipeline is small and I wanted explicit control over chunking, table handling, RRF,
thresholds and citations. Frameworks hide those decisions and add dependency weight.
The tradeoff is more code to maintain; at a larger scale I would reconsider.

**Q17. What is the latency budget?**
Local embedding is milliseconds; BM25 and dense search over a few thousand chunks are
milliseconds; 50 cross-encoder pairs are tens of milliseconds on CPU; Gemini generation
dominates at hundreds of milliseconds to seconds. The router and cache exist to avoid
the dominant costs, not the cheap ones.

**Q18. How do you prevent hallucinated numbers?**
Three ways: retrieve exact chunks and put them in the prompt; instruct the model to use
only those extracts and cite a page for every claim; generate the equity metric cards
from the JSON directly, not from the model's prose. Refusal is the final fallback.

**Q19. What is in session state and why?**
Chat messages, the last stock JSON, the RAG index and filename, chunk count, filters and
search history. Streamlit reruns the whole script on every interaction, so anything that
must survive a rerun lives in `st.session_state`.

**Q20. What would you do differently if you rebuilt it?**
Add answer-level evaluation (faithfulness, answer correctness, citation precision), a
proper ingestion service with pgvector, a learned or category-aware refusal threshold,
table extraction with a fallback for borderless tables, and a router that can consider
both pipelines instead of letting document mode override everything.

### Curveballs

**Q21. "Your context recall is only 68% — is that good?"**
For exact-fact retrieval over 1,376 pages with all facts required in five chunks, it is a
14-point improvement over a reasonable baseline, and the strict single-chunk number is
54%. The page-level citation is right 86% of the time. I would not call it solved; I
would call it measured, and I know which categories to fix next.

**Q22. "Isn't BM25 obsolete now?"**
No. It is complementary. It is cheap, exact, interpretable and strong on rare tokens —
which is exactly what financial numbers and statute codes are. The industry pattern is
hybrid retrieval plus reranking, not dense-only.

**Q23. "How do you know the chunking is right?"**
I don't assume it; the benchmark measures it. Numeric-table recall is the sensitive
metric, and it improved by 17 points when table-aware chunking and hybrid retrieval were
added. The remaining failures are mostly tables split across chunks and multi-detail
questions, which I can inspect chunk by chunk.

**Q24. "What was the hardest bug?"**
Pick a real one: Indian comma grouping breaking exact-number matching (fixed with the
digit-comma stripper in both the BM25 tokenizer and the eval normaliser), or cross-encoder
logits being negative and the refusal threshold needing calibration, or yfinance hanging
without a timeout. Tell it as symptom → diagnosis → fix → verification.

**Q25. "Why should I believe your numbers?"**
The harness is reproducible (`python -u -m evals.run_eval --mode both --retrieval-only`),
the questions are hand-verified against PDF pages, the metric is a deterministic string
check rather than an LLM judge, and the comparison uses the same questions and the same
embedding model for baseline and upgraded pipelines. The raw per-question records are
saved.

---

## 14. Code map (memorise this)

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI, session state, routing display, filters, charts, citations |
| `backend/ingestion.py` | PyMuPDF text + Markdown table extraction, metadata chunking |
| `backend/embeddings.py` | Local BGE / Gemini embeddings, query instruction, vector cache |
| `backend/vector_store.py` | BM25 + dense index, RRF, cross-encoder, metadata filters, refusal |
| `backend/llm_service.py` | SemanticRouter, Gemini client, report generation, cited RAG answers |
| `backend/stock_service.py` | Symbol resolution, yfinance fetch, timeout, retries, history |
| `backend/cache.py` | Redis with in-memory TTL fallback |
| `backend/schemas.py` | Pydantic filters, citations, requests/responses |
| `backend/config.py` | Central settings: models, top-k, thresholds, TTLs |
| `evals/run_eval.py` | Baseline vs upgraded Recall@5 and refusal benchmark |
| `evals/validate_eval.py` | Checks benchmark key facts against PDF pages |
| `tests/` | Unit + retrieval + refusal tests |
| `rag_processor.py`, `llm_analyzer.py` | Baseline V1 modules used by the eval harness |

---

## 15. Seven-day study plan

- **Day 1:** Sections 1–4. Say the pitch out loud 10 times. Draw the architecture from
  memory.
- **Day 2:** Section 5. Trace one query (`TCS`) through every function. Know the retry,
  timeout and cache story.
- **Day 3:** Section 6.1–6.3. Explain chunking, table extraction, BM25 tokenizer and
  embeddings without notes.
- **Day 4:** Section 6.4–6.5. Write the RRF formula from memory. Explain bi-encoder vs
  cross-encoder in 45 seconds.
- **Day 5:** Section 8. Memorise the table and the metric definitions. Practise the
  regression answer.
- **Day 6:** Section 13. Answer 10 random questions out loud, then the curveballs.
- **Day 7:** Full mock: 30-second pitch, whiteboard, 5-minute deep dive, 3 questions.
  Record yourself and cut filler words.
