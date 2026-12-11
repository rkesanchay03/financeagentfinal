import json
import re
import unicodedata
from pathlib import Path
import fitz

EVAL_PATH = Path("evals/annual_reports_eval.json")
REPORTS_DIR = Path("data/reports")


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s+", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def validate_eval_set() -> None:
    items = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    assert len(items) == 100, f"Expected 100 items, got {len(items)}"

    required_fields = {
        "id",
        "company",
        "fiscal_year",
        "doc_filename",
        "section",
        "source_page",
        "category",
        "question",
        "ground_truth",
        "evidence_text",
        "key_facts",
    }

    seen_ids = set()
    docs_cache: dict[str, fitz.Document] = {}
    failures: list[str] = []
    by_company: dict[str, int] = {}
    by_category: dict[str, int] = {}

    for item in items:
        missing = required_fields - set(item.keys())
        if missing:
            failures.append(f"{item.get('id', '?')}: missing fields {missing}")
            continue

        item_id = item["id"]
        if item_id in seen_ids:
            failures.append(f"{item_id}: duplicate id")
        seen_ids.add(item_id)

        by_company[item["company"]] = by_company.get(item["company"], 0) + 1
        by_category[item["category"]] = by_category.get(item["category"], 0) + 1

        pdf_path = REPORTS_DIR / item["doc_filename"]
        if not pdf_path.exists():
            failures.append(f"{item_id}: PDF not found at {pdf_path}")
            continue

        if item["doc_filename"] not in docs_cache:
            docs_cache[item["doc_filename"]] = fitz.open(pdf_path)
        doc = docs_cache[item["doc_filename"]]

        page_num = item["source_page"]
        if not (1 <= page_num <= len(doc)):
            failures.append(f"{item_id}: source_page {page_num} out of bounds (1..{len(doc)})")
            continue

        page_text_norm = _norm(doc[page_num - 1].get_text("text"))
        for fact in item["key_facts"]:
            if _norm(fact) not in page_text_norm:
                failures.append(f"{item_id} (P{page_num}): key_fact {fact!r} NOT found on page")

    print(f"Total items: {len(items)}")
    print(f"By company: {by_company}")
    print(f"By category: {by_category}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)
    print("ALL 100 EVAL ITEMS VERIFIED AGAINST PDF SOURCE PAGES.")


if __name__ == "__main__":
    validate_eval_set()
