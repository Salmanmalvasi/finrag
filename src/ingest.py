"""SEC EDGAR ingestion pipeline for downloading real 10-K and 10-Q HTML filings."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from src.config import Settings, settings

logger = logging.getLogger(__name__)

# Curated basket of 15 S&P 500 issuers across Tech, Semis, Cloud, Finance, Retail, Auto & Media
DEFAULT_COMPANIES: list[dict[str, str]] = [
    {"ticker": "AAPL", "company": "Apple Inc.", "cik": "0000320193"},
    {"ticker": "MSFT", "company": "Microsoft Corporation", "cik": "0000789019"},
    {"ticker": "NVDA", "company": "NVIDIA Corporation", "cik": "0001045810"},
    {"ticker": "AMZN", "company": "Amazon.com, Inc.", "cik": "0001018724"},
    {"ticker": "GOOGL", "company": "Alphabet Inc.", "cik": "0001652044"},
    {"ticker": "META", "company": "Meta Platforms, Inc.", "cik": "0001326801"},
    {"ticker": "TSLA", "company": "Tesla, Inc.", "cik": "0001318605"},
    {"ticker": "JPM", "company": "JPMorgan Chase & Co.", "cik": "0000019617"},
    {"ticker": "NFLX", "company": "Netflix, Inc.", "cik": "0001065280"},
    {"ticker": "AMD", "company": "Advanced Micro Devices, Inc.", "cik": "0000002488"},
    {"ticker": "ORCL", "company": "Oracle Corporation", "cik": "0001341439"},
    {"ticker": "CRM", "company": "Salesforce, Inc.", "cik": "0001108524"},
    {"ticker": "WMT", "company": "Walmart Inc.", "cik": "0000104169"},
    {"ticker": "GS", "company": "The Goldman Sachs Group, Inc.", "cik": "0000886982"},
    {"ticker": "V", "company": "Visa Inc.", "cik": "0001403161"},
]


@dataclass
class FilingRecord:
    """Manifest entry for one downloaded SEC filing."""

    ticker: str
    company: str
    cik: str
    filing: str
    quarter: str
    filing_date: str
    report_date: str
    accession_number: str
    primary_document: str
    source_url: str
    local_path: str
    raw_bytes: int


def _derive_period_label(form: str, report_date: str, filing_date: str) -> str:
    """Derive human-readable period label (e.g. FY2025 or Q2 2025) from report date."""
    date_str = report_date or filing_date
    try:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return "FY" if form == "10-K" else "Q"

    if form == "10-K":
        return f"FY{dt.year}"
    quarter_num = (dt.month - 1) // 3 + 1
    return f"Q{quarter_num} {dt.year}"


class SECEdgarClient:
    """Polite HTTP client for SEC EDGAR submissions & archives with retry and rate limiting."""

    SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{doc}"

    def __init__(self, cfg: Settings = settings) -> None:
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": cfg.sec_user_agent,
                "Accept-Encoding": "gzip, deflate",
            }
        )
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        remaining = self.cfg.sec_rate_limit_delay - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_request_ts = time.monotonic()

    def _get(self, url: str, retries: int = 3, timeout: int = 30) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(1, retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=timeout)
                if resp.status_code == 200:
                    return resp
                if resp.status_code in (429, 500, 502, 503, 504):
                    backoff = attempt * 1.5
                    logger.warning(
                        "SEC EDGAR returned %s for %s; retrying in %.1fs",
                        resp.status_code,
                        url,
                        backoff,
                    )
                    time.sleep(backoff)
                    continue
                resp.raise_for_status()
            except requests.RequestException as exc:
                last_exc = exc
                backoff = attempt * 1.5
                logger.warning("Request error on %s (%s); retry %d/%d", url, exc, attempt, retries)
                time.sleep(backoff)
        raise RuntimeError(f"Failed to fetch {url} after {retries} retries: {last_exc}")

    def fetch_recent_filings(
        self,
        ticker: str,
        company: str,
        cik: str,
        max_10k: int = 1,
        max_10q: int = 1,
        output_dir: Path | None = None,
    ) -> list[FilingRecord]:
        """Download latest 10-K and 10-Q primary HTML filings for a company."""
        out_dir = output_dir or self.cfg.raw_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        padded_cik = cik.zfill(10)
        submissions_url = self.SUBMISSIONS_URL.format(cik=padded_cik)
        data: dict[str, Any] = self._get(submissions_url).json()

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])
        primary_docs = recent.get("primaryDocument", [])

        counts = {"10-K": 0, "10-Q": 0}
        limits = {"10-K": max_10k, "10-Q": max_10q}
        records: list[FilingRecord] = []

        for form, accession, filing_date, report_date, primary_doc in zip(
            forms, accessions, filing_dates, report_dates, primary_docs
        ):
            if form not in limits or counts[form] >= limits[form]:
                continue
            if not primary_doc or not primary_doc.lower().endswith((".htm", ".html")):
                continue

            cik_int = int(padded_cik)
            accession_nodash = accession.replace("-", "")
            doc_url = self.ARCHIVE_URL.format(
                cik_int=cik_int,
                accession_nodash=accession_nodash,
                doc=primary_doc,
            )

            safe_form = form.replace("/", "-")
            filename = f"{ticker}_{safe_form}_{filing_date}.html"
            local_path = out_dir / filename

            if local_path.exists() and local_path.stat().st_size > 10_000:
                raw_bytes = local_path.stat().st_size
                logger.info("Cached filing found: %s (%d bytes)", filename, raw_bytes)
            else:
                logger.info("Downloading %s %s (%s)...", ticker, form, filing_date)
                resp = self._get(doc_url, timeout=45)
                local_path.write_bytes(resp.content)
                raw_bytes = len(resp.content)

            quarter = _derive_period_label(form, report_date, filing_date)
            records.append(
                FilingRecord(
                    ticker=ticker,
                    company=company,
                    cik=padded_cik,
                    filing=form,
                    quarter=quarter,
                    filing_date=filing_date,
                    report_date=report_date,
                    accession_number=accession,
                    primary_document=primary_doc,
                    source_url=doc_url,
                    local_path=str(local_path.relative_to(self.cfg.data_dir.parent)),
                    raw_bytes=raw_bytes,
                )
            )
            counts[form] += 1
            if counts["10-K"] >= limits["10-K"] and counts["10-Q"] >= limits["10-Q"]:
                break

        return records


def ingest_filings(
    companies: list[dict[str, str]] | None = None,
    max_10k: int = 1,
    max_10q: int = 1,
    cfg: Settings = settings,
) -> list[FilingRecord]:
    """Download SEC filings for all configured companies and write data/raw/manifest.json."""
    target_companies = companies or DEFAULT_COMPANIES
    client = SECEdgarClient(cfg=cfg)
    all_records: list[FilingRecord] = []

    t0 = time.perf_counter()
    for comp in target_companies:
        recs = client.fetch_recent_filings(
            ticker=comp["ticker"],
            company=comp["company"],
            cik=comp["cik"],
            max_10k=max_10k,
            max_10q=max_10q,
            output_dir=cfg.raw_dir,
        )
        all_records.extend(recs)

    elapsed_s = time.perf_counter() - t0
    total_mb = sum(r.raw_bytes for r in all_records) / (1024 * 1024)

    manifest_path = cfg.raw_dir / "manifest.json"
    manifest_payload = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "filing_count": len(all_records),
        "company_count": len({r.ticker for r in all_records}),
        "total_raw_bytes": sum(r.raw_bytes for r in all_records),
        "total_raw_mb": round(total_mb, 2),
        "elapsed_seconds": round(elapsed_s, 2),
        "filings": [asdict(r) for r in all_records],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    logger.info(
        "Ingested %d filings across %d companies (%.2f MB) in %.2fs -> %s",
        len(all_records),
        manifest_payload["company_count"],
        total_mb,
        elapsed_s,
        manifest_path,
    )
    return all_records


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description="Download real SEC 10-K/10-Q HTML filings.")
    parser.add_argument("--max-10k", type=int, default=1, help="Latest 10-K count per company")
    parser.add_argument("--max-10q", type=int, default=1, help="Latest 10-Q count per company")
    args = parser.parse_args()
    ingest_filings(max_10k=args.max_10k, max_10q=args.max_10q)


if __name__ == "__main__":
    main()
