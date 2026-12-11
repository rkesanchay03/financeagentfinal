"""Download the 4 public Indian listed-company annual reports used by the eval suite."""

from pathlib import Path
import requests

REPORTS = {
    "RIL_AR_2025.pdf": "https://www.ril.com/sites/default/files/reports/RIL-Integrated-Annual-Report-2024-25.pdf",
    "AIRTEL_AR_2025.pdf": "https://assets.airtel.in/static-assets/cms/investor/docs/annual_results_2024_25/Integrated_Report_and_Annual_Financial_Statements.pdf",
    "HDFCBANK_AR_2025.pdf": "https://www.hdfc.bank.in/content/dam/hdfcbankpws/in/en/pdf/annual-reports/2024-25/HDFC_Bank_Annual_Report_2024_25-310202.pdf",
    "INFY_AR_2026.pdf": "https://www.bseindia.com/xml-data/corpfiling/attachhis/19dd605c-2b6b-4084-8dca-9d578a3eb7a0.pdf",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


def main() -> None:
    out_dir = Path("data/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in REPORTS.items():
        dest = out_dir / filename
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"Skipping {filename} (already downloaded)")
            continue
        print(f"Downloading {filename}...")
        resp = requests.get(url, headers=HEADERS, timeout=120, allow_redirects=True)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        print(f"Saved {dest} ({len(resp.content):,} bytes)")


if __name__ == "__main__":
    main()
