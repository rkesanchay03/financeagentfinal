"""Hybrid (BM25 + Dense RRF) vector retrieval with Cross-Encoder reranking and pgvector support."""

import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Optional

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TORCH", "1")

import numpy as np
from rank_bm25 import BM25Okapi

from backend.config import get_settings
from backend.embeddings import embed_query, embed_texts
from backend.ingestion import ChunkRecord
from backend.schemas import MetadataFilter

logger = logging.getLogger("finsight.vector_store")

_reranker_cache: dict[str, object] = {}


def _get_reranker(model_name: str):
    if model_name not in _reranker_cache:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading cross-encoder reranker %s on %s", model_name, device)
        _reranker_cache[model_name] = CrossEncoder(model_name, device=device)
    return _reranker_cache[model_name]


def tokenize_for_bm25(text: str) -> list[str]:
    """Financial-aware tokenizer preserving decimals, trailing %, and block/act codes."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*%?", text)


@dataclass
class RetrievedChunk:
    doc_filename: str
    company: str
    fiscal_year: str
    section: str
    page_number: int
    chunk_type: str
    chunk_text: str
    score: float
    rrf_score: float
    rerank_score: Optional[float] = None


def _matches_filter(chunk: ChunkRecord, flt: Optional[MetadataFilter]) -> bool:
    if flt is None:
        return True
    if flt.company and chunk.company.lower() != flt.company.lower():
        return False
    if flt.fiscal_year and chunk.fiscal_year.lower() != flt.fiscal_year.lower():
        return False
    if flt.section and chunk.section.lower() != flt.section.lower():
        return False
    if flt.doc_filename and chunk.doc_filename.lower() != flt.doc_filename.lower():
        return False
    return True


class HybridVectorStore:
    """
    Production hybrid retriever supporting pgvector (when DATABASE_URL is configured)
    and vectorized NumPy in-memory storage as a zero-dependency fallback.
    """

    def __init__(self, use_pgvector: Optional[bool] = None, embedding_provider: Optional[str] = None):
        settings = get_settings()
        self.embedding_provider = embedding_provider or settings.embedding_provider
        self._use_pgvector = False

        self.records: list[ChunkRecord] = []
        self._matrix: Optional[np.ndarray] = None
        self._bm25: Optional[BM25Okapi] = None
        self._tokenized_corpus: list[list[str]] = []

    @property
    def is_pgvector_active(self) -> bool:
        return self._use_pgvector

    @property
    def total_chunks(self) -> int:
        if self._use_pgvector:
            session = get_session()
            if session is not None:
                try:
                    return session.query(DocumentChunkRecord).count()
                finally:
                    session.close()
        return len(self.records)

    def add_chunks(
        self,
        records: list[ChunkRecord],
        embeddings: Optional[list[list[float]]] = None,
        pages_parsed: int = 0,
    ) -> int:
        if not records:
            return 0

        if embeddings is None:
            embeddings = embed_texts(
                [r.chunk_text for r in records],
                provider=self.embedding_provider,
                is_query=False,
            )

        if self._use_pgvector:
            session = get_session()
            if session is not None:
                try:
                    first = records[0]
                    doc_row = DocumentRecord(
                        doc_filename=first.doc_filename,
                        company=first.company,
                        fiscal_year=first.fiscal_year,
                        pages_parsed=pages_parsed,
                    )
                    session.add(doc_row)
                    session.flush()

                    chunk_rows = [
                        DocumentChunkRecord(
                            document_id=doc_row.id,
                            doc_filename=rec.doc_filename,
                            company=rec.company,
                            fiscal_year=rec.fiscal_year,
                            section=rec.section,
                            page_number=rec.page_number,
                            chunk_index=rec.chunk_index,
                            chunk_type=rec.chunk_type,
                            chunk_text=rec.chunk_text,
                            embedding=vec,
                        )
                        for rec, vec in zip(records, embeddings)
                    ]
                    session.bulk_save_objects(chunk_rows)
                    session.commit()
                    return len(records)
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()

        # In-memory vectorized NumPy + BM25 index
        mat = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        mat = mat / norms

        self.records.extend(records)
        self._matrix = mat if self._matrix is None else np.vstack([self._matrix, mat])
        self._tokenized_corpus.extend(tokenize_for_bm25(r.chunk_text) for r in records)
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        return len(records)

    def _fetch_pgvector_candidates(
        self,
        query_vec: list[float],
        flt: Optional[MetadataFilter],
        limit: int,
    ) -> list[tuple[ChunkRecord, float]]:
        session = get_session()
        if session is None:
            return []
        try:
            dist_expr = DocumentChunkRecord.embedding.cosine_distance(query_vec)
            stmt = select(DocumentChunkRecord, (1.0 - dist_expr).label("sim"))
            if flt:
                if flt.company:
                    stmt = stmt.where(DocumentChunkRecord.company.ilike(flt.company))
                if flt.fiscal_year:
                    stmt = stmt.where(DocumentChunkRecord.fiscal_year.ilike(flt.fiscal_year))
                if flt.section:
                    stmt = stmt.where(DocumentChunkRecord.section.ilike(flt.section))
                if flt.doc_filename:
                    stmt = stmt.where(DocumentChunkRecord.doc_filename.ilike(flt.doc_filename))
            stmt = stmt.order_by(dist_expr).limit(limit)
            rows = session.execute(stmt).all()
            out = []
            for row, sim in rows:
                rec = ChunkRecord(
                    doc_filename=row.doc_filename,
                    company=row.company,
                    fiscal_year=row.fiscal_year,
                    section=row.section,
                    page_number=row.page_number,
                    chunk_index=row.chunk_index,
                    chunk_type=row.chunk_type,
                    chunk_text=row.chunk_text,
                )
                out.append((rec, float(sim)))
            return out
        finally:
            session.close()

    def _fetch_pg_filtered_all(self, flt: Optional[MetadataFilter]) -> list[ChunkRecord]:
        session = get_session()
        if session is None:
            return []
        try:
            stmt = select(DocumentChunkRecord)
            if flt:
                if flt.company:
                    stmt = stmt.where(DocumentChunkRecord.company.ilike(flt.company))
                if flt.fiscal_year:
                    stmt = stmt.where(DocumentChunkRecord.fiscal_year.ilike(flt.fiscal_year))
                if flt.section:
                    stmt = stmt.where(DocumentChunkRecord.section.ilike(flt.section))
                if flt.doc_filename:
                    stmt = stmt.where(DocumentChunkRecord.doc_filename.ilike(flt.doc_filename))
            rows = session.scalars(stmt).all()
            return [
                ChunkRecord(
                    doc_filename=r.doc_filename,
                    company=r.company,
                    fiscal_year=r.fiscal_year,
                    section=r.section,
                    page_number=r.page_number,
                    chunk_index=r.chunk_index,
                    chunk_type=r.chunk_type,
                    chunk_text=r.chunk_text,
                )
                for r in rows
            ]
        finally:
            session.close()

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[MetadataFilter] = None,
        use_reranker: Optional[bool] = None,
        candidate_pool: Optional[int] = None,
    ) -> tuple[list[RetrievedChunk], float, bool]:
        """
        Execute Hybrid (BM25 + Dense RRF) search + Cross-Encoder reranking.
        Returns (results, top_confidence, should_refuse).
        """
        settings = get_settings()
        pool_k = candidate_pool or settings.retrieval_candidates
        rerank_enabled = settings.enable_reranker if use_reranker is None else use_reranker
        query_vec = embed_query(query, provider=self.embedding_provider)

        if self._use_pgvector:
            dense_hits = self._fetch_pgvector_candidates(query_vec, filters, limit=pool_k)
            filtered_records = self._fetch_pg_filtered_all(filters)
            if not filtered_records:
                return [], 0.0, True

            tokenized = [tokenize_for_bm25(r.chunk_text) for r in filtered_records]
            bm25 = BM25Okapi(tokenized)
            q_tokens = tokenize_for_bm25(query)
            bm25_scores = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(filtered_records))
            bm25_order = np.argsort(bm25_scores)[::-1][:pool_k]

            key_to_rec: dict[tuple[str, int, int], ChunkRecord] = {}
            rrf_scores: dict[tuple[str, int, int], float] = {}
            for rank, (rec, _) in enumerate(dense_hits, start=1):
                k = (rec.doc_filename, rec.page_number, rec.chunk_index)
                key_to_rec[k] = rec
                rrf_scores[k] = rrf_scores.get(k, 0.0) + 1.0 / (60.0 + rank)
            for rank, idx in enumerate(bm25_order, start=1):
                if bm25_scores[idx] <= 0:
                    continue
                rec = filtered_records[int(idx)]
                k = (rec.doc_filename, rec.page_number, rec.chunk_index)
                key_to_rec[k] = rec
                rrf_scores[k] = rrf_scores.get(k, 0.0) + 1.0 / (60.0 + rank)

            sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)[:pool_k]
            candidates = [(key_to_rec[k], rrf_scores[k]) for k in sorted_keys]
        else:
            if not self.records or self._matrix is None:
                return [], 0.0, True

            eligible_indices = [i for i, rec in enumerate(self.records) if _matches_filter(rec, filters)]
            if not eligible_indices:
                return [], 0.0, True

            q_arr = np.asarray(query_vec, dtype=np.float32)
            q_norm = np.linalg.norm(q_arr)
            if q_norm > 0:
                q_arr = q_arr / q_norm

            sub_mat = self._matrix[eligible_indices]
            dense_sims = sub_mat @ q_arr
            dense_local_order = np.argsort(dense_sims)[::-1][:pool_k]

            q_tokens = tokenize_for_bm25(query)
            if self._bm25 is not None and q_tokens:
                all_bm25 = self._bm25.get_scores(q_tokens)
                sub_bm25 = np.asarray([all_bm25[i] for i in eligible_indices], dtype=np.float32)
                bm25_local_order = np.argsort(sub_bm25)[::-1][:pool_k]
            else:
                sub_bm25 = np.zeros(len(eligible_indices), dtype=np.float32)
                bm25_local_order = np.array([], dtype=int)

            rrf_by_global: dict[int, float] = {}
            for rank, local_idx in enumerate(dense_local_order, start=1):
                g_idx = eligible_indices[int(local_idx)]
                rrf_by_global[g_idx] = rrf_by_global.get(g_idx, 0.0) + 1.0 / (60.0 + rank)
            for rank, local_idx in enumerate(bm25_local_order, start=1):
                if sub_bm25[int(local_idx)] <= 0:
                    continue
                g_idx = eligible_indices[int(local_idx)]
                rrf_by_global[g_idx] = rrf_by_global.get(g_idx, 0.0) + 1.0 / (60.0 + rank)

            sorted_global = sorted(rrf_by_global.keys(), key=lambda g: rrf_by_global[g], reverse=True)[:pool_k]
            candidates = [(self.records[g], rrf_by_global[g]) for g in sorted_global]

        if not candidates:
            return [], 0.0, True

        if rerank_enabled:
            reranker = _get_reranker(settings.reranker_model)
            pairs = [(query, rec.chunk_text) for rec, _ in candidates]
            rerank_logits = reranker.predict(pairs, show_progress_bar=False)
            enriched = [
                RetrievedChunk(
                    doc_filename=rec.doc_filename,
                    company=rec.company,
                    fiscal_year=rec.fiscal_year,
                    section=rec.section,
                    page_number=rec.page_number,
                    chunk_type=rec.chunk_type,
                    chunk_text=rec.chunk_text,
                    score=float(r_score),
                    rrf_score=float(rrf_s),
                    rerank_score=float(r_score),
                )
                for (rec, rrf_s), r_score in zip(candidates, rerank_logits)
            ]
            enriched.sort(key=lambda x: x.score, reverse=True)
            top_results = enriched[:top_k]
            confidence = top_results[0].score if top_results else -99.0
            refuse = confidence < settings.min_rerank_score
            return top_results, confidence, refuse

        top_results = [
            RetrievedChunk(
                doc_filename=rec.doc_filename,
                company=rec.company,
                fiscal_year=rec.fiscal_year,
                section=rec.section,
                page_number=rec.page_number,
                chunk_type=rec.chunk_type,
                chunk_text=rec.chunk_text,
                score=float(rrf_s),
                rrf_score=float(rrf_s),
                rerank_score=None,
            )
            for rec, rrf_s in candidates[:top_k]
        ]
        confidence = top_results[0].score if top_results else 0.0
        refuse = confidence < settings.min_rrf_score
        return top_results, confidence, refuse


_global_store: Optional[HybridVectorStore] = None


def get_vector_store() -> HybridVectorStore:
    """Return singleton HybridVectorStore for the FastAPI backend."""
    global _global_store
    if _global_store is None:
        _global_store = HybridVectorStore()
    return _global_store
