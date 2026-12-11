from evals.run_eval import is_chunk_hit, normalize_text, top_k_search


def test_normalize_text_handles_ligatures_and_hyphens():
    raw = "The ﬁnance team reported\nBlock SP (West)-\nCBM-2001/1 output."
    norm = normalize_text(raw)
    assert "finance" in norm
    assert "block sp (west)-cbm-2001/1" in norm


def test_is_chunk_hit_requires_all_key_facts():
    chunk = "Consolidated revenue was 10,71,174 crore and EBITDA was 1,83,422 crore."
    assert is_chunk_hit(chunk, ["10,71,174", "1,83,422"])
    assert not is_chunk_hit(chunk, ["10,71,174", "81,309"])


def test_top_k_search_returns_sorted_matches():
    chunks = ["irrelevant text", "target revenue", "close revenue"]
    embs = [[0.0, 1.0], [1.0, 0.0], [0.8, 0.6]]
    labels = ["docA.pdf", "docB.pdf", "docA.pdf"]
    res = top_k_search([1.0, 0.0], chunks, embs, labels, top_k=2)
    assert len(res) == 2
    assert res[0][0] == "target revenue"
    assert res[0][2] == "docB.pdf"
    assert res[1][0] == "close revenue"
