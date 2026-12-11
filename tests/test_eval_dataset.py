import json
from pathlib import Path


def test_eval_dataset_schema_and_counts():
    eval_path = Path("evals/annual_reports_eval.json")
    assert eval_path.exists(), "evals/annual_reports_eval.json must exist"

    items = json.loads(eval_path.read_text(encoding="utf-8"))
    assert len(items) == 100

    companies = {}
    ids = set()
    for item in items:
        assert item["id"] not in ids
        ids.add(item["id"])
        assert item["question"].strip()
        assert item["ground_truth"].strip()
        assert item["source_page"] >= 1
        assert len(item["key_facts"]) >= 1
        companies[item["company"]] = companies.get(item["company"], 0) + 1

    assert len(companies) == 4
    assert all(count == 25 for count in companies.values())
