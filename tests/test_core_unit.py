from rag_processor import chunk_text, cosine_similarity
from stock_fetcher import resolve_symbol
from llm_analyzer import SemanticRouter


def test_chunk_text_respects_overlap_and_non_empty():
    text = ("Revenue grew by 12 percent in FY25. " * 60).strip()
    chunks = chunk_text(text, chunk_size=1000, chunk_overlap=200)
    assert len(chunks) >= 2
    assert all(len(c) <= 1000 for c in chunks)
    # Consecutive chunks should share overlapping content
    assert chunks[0][-100:] in chunks[1] or chunks[1][:100] in chunks[0]


def test_cosine_similarity_edge_cases():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_resolve_symbol_indian_equities():
    assert resolve_symbol("TCS") == "TCS.NS"
    assert resolve_symbol("tell me about Tata Motors") == "TATAMOTORS.NS"
    assert resolve_symbol("INFY.NS") == "INFY.NS"


def test_semantic_router_explicit_ticker_fast_path():
    router = SemanticRouter()
    assert router.route("TCS.NS", None) == "new_report"
    assert router.route("RELIANCE.BO", None) == "new_report"
