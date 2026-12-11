import fitz
import pytest

from backend.ingestion import ChunkRecord, _rows_to_markdown_table, detect_section, parse_pdf_to_chunks
from backend.llm_service import answer_rag_with_citations
from backend.schemas import MetadataFilter
from backend.vector_store import HybridVectorStore, tokenize_for_bm25


def test_rows_to_markdown_table_formats_financial_table():
    rows = [
        ["Metric", "FY25", "FY24"],
        ["Revenue", "10,71,174", "10,00,122"],
        ["PAT", "81,309", "79,020"],
    ]
    md = _rows_to_markdown_table(rows)
    assert "| Metric | FY25 | FY24 |" in md
    assert "| Revenue | 10,71,174 | 10,00,122 |" in md


def test_parse_pdf_to_chunks_extracts_page_numbers_and_metadata(tmp_path):
    pdf_path = tmp_path / "TCS_AR_2025.pdf"
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Financial Highlights\nConsolidated revenue grew 12% to 2,50,000 crore in FY25.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Risk Management\nZero Trust cybersecurity architecture prevents unauthorized access.")
    doc.save(pdf_path)
    doc.close()

    records, pages = parse_pdf_to_chunks(
        str(pdf_path),
        doc_filename="TCS_AR_2025.pdf",
        company="TCS",
        fiscal_year="FY25",
    )
    assert pages == 2
    assert len(records) >= 2
    assert records[0].page_number == 1
    assert records[0].section == "Financial Highlights"
    assert records[1].page_number == 2
    assert records[1].section == "Risk and Governance"


def test_tokenize_for_bm25_preserves_codes_and_unifies_indian_commas():
    tokens = tokenize_for_bm25("Block SP (West)-CBM-2001/1 revenue 10,71,174 and Sec 115BAA 25.17%")
    assert "cbm-2001/1" in tokens
    assert "1071174" in tokens
    assert "115baa" in tokens
    assert "25.17%" in tokens


def test_hybrid_vector_store_filters_and_rerank_disabled(monkeypatch):
    # Deterministic 4-dim mock embeddings so test runs completely offline
    def fake_embed_texts(texts, provider=None, is_query=False, use_cache=True):
        out = []
        for t in texts:
            tl = t.lower()
            out.append([
                1.0 if "cbm-2001/1" in tl else 0.1,
                1.0 if "gnpa" in tl else 0.1,
                1.0 if "reliance" in tl else 0.1,
                0.5,
            ])
        return out

    monkeypatch.setattr("backend.vector_store.embed_texts", fake_embed_texts)
    monkeypatch.setattr("backend.vector_store.embed_query", lambda q, provider=None: fake_embed_texts([q])[0])

    store = HybridVectorStore(use_pgvector=False)
    recs = [
        ChunkRecord("RIL_AR_2025.pdf", "Reliance Industries", "FY25", "Segment Performance", 13, 0, "text", "CBM-2001/1 gas output rose 30%."),
        ChunkRecord("HDFCBANK_AR_2025.pdf", "HDFC Bank", "FY25", "Financial Highlights", 12, 0, "text", "GNPA stood at 1.33 percent."),
    ]
    store.add_chunks(recs)

    hits, conf, refused = store.search(
        "What is GNPA?",
        top_k=5,
        filters=MetadataFilter(company="HDFC Bank"),
        use_reranker=False,
    )
    assert not refused
    assert len(hits) == 1
    assert hits[0].company == "HDFC Bank"
    assert hits[0].page_number == 12


def test_low_confidence_refusal_returns_refused_without_llm_call(monkeypatch):
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return "should not happen"

    monkeypatch.setattr("backend.llm_service.call_gemini_api", fail_if_called)
    resp = answer_rag_with_citations("Who won IPL 2030?", [], confidence=-8.0, refused=True)
    assert resp.refused is True
    assert not called
    assert "cannot answer this question reliably" in resp.answer.lower()
