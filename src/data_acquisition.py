"""Data acquisition module for the Fremont Bridge Bicycle Counter dataset.

Downloads the complete official CSV from the City of Seattle Open Data Portal,
validates the HTTP response and CSV structure, preserves the raw file unchanged
in data/raw/, and records source metadata.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

OFFICIAL_PAGE_URL = (
    "https://cos-data.seattle.gov/Transportation/"
    "Fremont-Bridge-Combined-Bicycle-and-Scooter-Counte/65db-xm6k/data_preview"
)
PRIMARY_CSV_URL = (
    "https://cos-data.seattle.gov/api/v3/views/65db-xm6k/export.csv?accessType=DOWNLOAD"
)
ALTERNATIVE_CSV_URL = (
    "https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD"
)
ENDPOINTS = [PRIMARY_CSV_URL, ALTERNATIVE_CSV_URL]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_FILENAME = "fremont_bridge_bicycle_counter_raw.csv"
METADATA_FILENAME = "dataset_metadata.json"

MANUAL_DOWNLOAD_INSTRUCTIONS = f"""
Manual download instructions:
1. Open the official City of Seattle Open Data dataset page in a web browser:
   {OFFICIAL_PAGE_URL}
2. Click Export -> CSV, or open one of the direct download URLs:
   - Primary:     {PRIMARY_CSV_URL}
   - Alternative: {ALTERNATIVE_CSV_URL}
3. Save the unmodified CSV file to:
   {RAW_DIR / RAW_FILENAME}
4. Re-run this script with --verify-only to validate the file and record metadata.
"""


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for integrity tracking."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_csv_content(file_path: Path, min_rows: int = 10000) -> Dict[str, object]:
    """Validate that a file is a readable, complete CSV with expected date column."""
    if not file_path.exists() or file_path.stat().st_size == 0:
        raise ValueError(f"CSV file is missing or empty: {file_path}")

    with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(8192)
        if not sample.strip():
            raise ValueError("CSV file contains only whitespace.")
        lower_sample = sample.lstrip().lower()
        if lower_sample.startswith("<!doctype html") or lower_sample.startswith("<html"):
            raise ValueError("Downloaded content appears to be HTML, not a CSV.")

        f.seek(0)
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("CSV file has no header row.") from exc

        header = [h.strip() for h in header]
        if len(header) < 2:
            raise ValueError(f"Unexpected CSV header with fewer than 2 columns: {header}")
        if not any("date" in h.lower() for h in header):
            raise ValueError(f"CSV header does not contain a Date column: {header}")

        row_count = 0
        first_row: Optional[List[str]] = None
        last_row: Optional[List[str]] = None
        bad_width_rows = 0
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if first_row is None:
                first_row = row
            last_row = row
            row_count += 1
            if len(row) != len(header):
                bad_width_rows += 1

    if row_count < min_rows:
        raise ValueError(
            f"CSV appears incomplete ({row_count} rows; expected at least {min_rows})."
        )

    return {
        "columns": header,
        "column_count": len(header),
        "row_count": row_count,
        "bad_width_rows": bad_width_rows,
        "first_row": first_row,
        "last_row": last_row,
        "file_size_bytes": file_path.stat().st_size,
        "sha256": compute_sha256(file_path),
    }


def download_csv(
    output_path: Path = RAW_DIR / RAW_FILENAME,
    endpoints: Optional[List[str]] = None,
    timeout: Tuple[int, int] = (20, 180),
) -> Tuple[Path, str, Dict[str, object]]:
    """Attempt to download the complete official CSV from Seattle Open Data endpoints."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    urls = endpoints or ENDPOINTS
    errors: List[str] = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; FremontBridgeDataScienceProject/1.0; "
            "+https://cos-data.seattle.gov)"
        ),
        "Accept": "text/csv,text/plain,*/*",
    }

    for url in urls:
        tmp_path = output_path.with_suffix(".csv.download")
        try:
            print(f"Attempting download from: {url}")
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "")
                if "html" in content_type.lower():
                    raise ValueError(f"Unexpected Content-Type '{content_type}' (HTML response).")

                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            f.write(chunk)

                validation = validate_csv_content(tmp_path)
                validation["http_status"] = resp.status_code
                validation["content_type"] = content_type

            shutil.move(str(tmp_path), str(output_path))
            print(
                f"Download successful: {validation['row_count']:,} rows, "
                f"{validation['column_count']} columns "
                f"({validation['file_size_bytes']:,} bytes)."
            )
            return output_path, url, validation

        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            err_msg = f"{url} -> {type(exc).__name__}: {exc}"
            errors.append(err_msg)
            print(f"Endpoint failed: {err_msg}")

    error_report = "\n".join(f"  - {e}" for e in errors)
    raise RuntimeError(
        f"All official download endpoints failed:\n{error_report}\n{MANUAL_DOWNLOAD_INSTRUCTIONS}"
    )


def save_metadata(
    source_url: str,
    validation: Dict[str, object],
    output_path: Path = RAW_DIR / RAW_FILENAME,
    metadata_path: Path = RAW_DIR / METADATA_FILENAME,
    acquisition_method: str = "direct_http_download",
    notes: str = "",
) -> Path:
    """Persist dataset provenance and validation metadata as JSON."""
    metadata = {
        "dataset_name": "Fremont Bridge Bicycle Counter (Combined Bicycle and Scooter Counter)",
        "provider": "City of Seattle Open Data Portal",
        "official_page_url": OFFICIAL_PAGE_URL,
        "primary_csv_url": PRIMARY_CSV_URL,
        "alternative_csv_url": ALTERNATIVE_CSV_URL,
        "source_url_used": source_url,
        "acquisition_method": acquisition_method,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "notes": notes,
        "validation": validation,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata_path


def ingest_local_official_copy(
    local_path: Path,
    output_path: Path = RAW_DIR / RAW_FILENAME,
    source_url: str = PRIMARY_CSV_URL,
    notes: str = "",
) -> Tuple[Path, Dict[str, object]]:
    """Copy a user-provided unmodified official CSV export into data/raw/ and validate it."""
    if not local_path.exists():
        raise FileNotFoundError(f"Local official CSV not found: {local_path}")
    validation = validate_csv_content(local_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_path, output_path)
    # Confirm copy integrity matches original
    copied_sha = compute_sha256(output_path)
    if copied_sha != validation["sha256"]:
        raise RuntimeError("SHA-256 mismatch after copying raw CSV into data/raw/.")
    save_metadata(
        source_url=source_url,
        validation=validation,
        output_path=output_path,
        acquisition_method="local_unmodified_official_export",
        notes=notes,
    )
    return output_path, validation


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Download and validate the official Fremont Bridge Bicycle Counter CSV."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate an existing data/raw/fremont_bridge_bicycle_counter_raw.csv without downloading.",
    )
    parser.add_argument(
        "--local-fallback",
        type=str,
        default=None,
        help="Path to an unmodified official CSV export to copy into data/raw/ if download fails.",
    )
    args = parser.parse_args()

    raw_path = RAW_DIR / RAW_FILENAME

    if args.verify_only:
        validation = validate_csv_content(raw_path)
        print(json.dumps(validation, indent=2))
        return

    try:
        out_path, used_url, validation = download_csv(output_path=raw_path)
        meta_path = save_metadata(
            source_url=used_url,
            validation=validation,
            output_path=out_path,
            acquisition_method="direct_http_download",
        )
        print(f"Saved metadata to: {meta_path}")
    except RuntimeError as exc:
        print(str(exc))
        if args.local_fallback:
            fallback_path = Path(args.local_fallback)
            print(f"\nFalling back to unmodified local official CSV: {fallback_path}")
            out_path, validation = ingest_local_official_copy(
                local_path=fallback_path,
                output_path=raw_path,
                source_url=ALTERNATIVE_CSV_URL,
                notes=(
                    f"Direct HTTP download failed in the current environment; "
                    f"copied unmodified official CSV from {fallback_path.name}."
                ),
            )
            print(
                f"Validated local official copy: {validation['row_count']:,} rows, "
                f"{validation['column_count']} columns."
            )
        else:
            raise


if __name__ == "__main__":
    main()
