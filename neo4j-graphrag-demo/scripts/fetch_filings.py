"""Fetch the 4 demo 10-K filings and write Item-boundary chunks to data/chunks/.

Usage:
    uv run python scripts/fetch_filings.py

Idempotent: skips a filing if its JSONL already exists.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Make the package importable when running from a source checkout
# before `uv pip install -e .` has been executed.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sec_graphrag.ingest import ingest_filing  # noqa: E402

# (ticker, form, fiscal_year) for the 4 demo filings.
DEMO_FILINGS: list[tuple[str, str, int]] = [
    ("AAPL", "10-K", 2023),  # Apple FY2023, filed Nov 2023
    ("NVDA", "10-K", 2024),  # NVIDIA FY2024, filed Feb 2024
    ("MSFT", "10-K", 2023),  # Microsoft FY2023, filed Jul 2023
    ("TSLA", "10-K", 2023),  # Tesla FY2023, filed Jan 2024
]


async def main() -> int:
    chunks_dir = ROOT / "data" / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    successful = 0

    for ticker, form, year in DEMO_FILINGS:
        out_path = chunks_dir / f"{ticker}_{form}_{year}.jsonl"
        if out_path.exists() and out_path.stat().st_size > 0:
            # Count existing chunks for reporting
            existing = sum(1 for _ in out_path.open(encoding="utf-8"))
            print(f"[skip] {out_path.name} already exists ({existing} chunks)")
            total_chunks += existing
            successful += 1
            continue

        print(f"[fetch] {ticker} {form} FY{year}...", flush=True)
        try:
            meta, chunks = await ingest_filing(ticker, form, year)
        except Exception as e:  # noqa: BLE001
            print(f"[error] {ticker} FY{year}: {e}", file=sys.stderr)
            continue

        if not chunks:
            print(f"[warn] {ticker} FY{year}: 0 chunks produced")
            continue

        with out_path.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(chunk.model_dump_json() + "\n")

        item_counts: dict[str, int] = {}
        for c in chunks:
            item_counts[c.item.value] = item_counts.get(c.item.value, 0) + 1
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(item_counts.items()))
        print(
            f"[ok]    {ticker} FY{year}: accession={meta.accession_no} "
            f"| {len(chunks)} chunks ({breakdown})"
        )
        total_chunks += len(chunks)
        successful += 1

    print(
        f"\nDone: {successful}/{len(DEMO_FILINGS)} filings ingested, "
        f"{total_chunks} total chunks written to {chunks_dir}"
    )
    return 0 if successful > 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
