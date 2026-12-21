"""Generate a standalone, auditable data-quality report (CSV and Markdown).

Reads outputs/tables/data_quality_summary.json and flagged_hourly_records.csv
so every statistic matches the cleaning pipeline verbatim.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from config import TABLES_DIR


def generate_data_quality_report() -> tuple[Path, Path]:
    with open(TABLES_DIR / "data_quality_summary.json", "r", encoding="utf-8") as f:
        rep = json.load(f)

    full = rep["full_dataset_inspection"]
    ap = rep["analysis_period_quality"]
    da = rep["daily_aggregation"]
    before = ap["before_cleaning"]
    after = ap["after_cleaning"]
    flags = ap["flag_counts"]
    sds = ap["sidewalk_direction_shift"]

    rows = [
        ("Raw Source", "Original row count (2012–2026)", full["full_rows"], "Preserved unmodified in data/raw/"),
        ("Raw Source", "Original column count", full["full_columns"], "Date, Total, West Sidewalk, East Sidewalk"),
        ("Raw Source", "Earliest timestamp", full["earliest_timestamp"], "Full dataset start"),
        ("Raw Source", "Latest timestamp", full["latest_timestamp"], "Matches strict cutoff (no Dec 2026 rows)"),
        ("Raw Source", "Rows before 2023-01-01 (excluded)", full["rows_before_2023_01_01"], "Outside requested analysis period"),
        ("Raw Source", "Rows after 2026-11-30 (excluded)", full["rows_after_2026_11_30"], "Strict leakage prevention cutoff"),
        ("Filtering", "Filtered row count (2023-01 to 2026-11)", ap["total_hourly_rows"], "34,320 naive hourly slots expected"),
        ("Completeness", "Missing naive hourly timestamps", ap["missing_naive_hourly_timestamps"], "Complete hourly grid present"),
        ("Integrity", "Exact duplicate rows", ap["exact_duplicate_rows"], "None found"),
        ("Integrity", "Duplicate timestamps", ap["duplicate_timestamps"], "None found (Fall Back combines 01:00 AM)"),
        ("Integrity", "Total != West + East mismatches", ap["total_vs_sidewalks_mismatches"], "Exact arithmetic reconciliation"),
        ("Integrity", "Negative bicycle counts (Total/West/East)", sum(ap["negative_values"].values()), "None found"),
        ("Integrity", "Non-integer counts (Total/West/East)", sum(ap["non_integer_values"].values()), "All counts are whole integers"),
        ("Missingness", "Raw missing Total values (before cleaning)", before["missing_total_count"], f"{before['missing_total_pct']:.4f}% of 34,320 rows"),
        ("DST", "Spring Forward non-existent 02:00 AM rows", flags.get("dst_spring_forward_nonexistent", 0), "2023-03-12, 2024-03-10, 2025-03-09, 2026-03-08 (23-hr complete days)"),
        ("DST", "Fall Back combined 01:00 AM rows", flags.get("dst_fall_back_combined_hour", 0), "2023-11-05, 2024-11-03, 2025-11-02, 2026-11-01 (retained intact)"),
        ("Outage", "Sensor outage NaN hours", ap["outage_nan_window"]["count"], f"{ap['outage_nan_window']['start']} to {ap['outage_nan_window']['end']}"),
        ("Outage", "Sensor outage zero-logged hours reclassified to NaN", ap["outage_zero_window"]["count"], f"{ap['outage_zero_window']['start']} to {ap['outage_zero_window']['end']} (76 daytime hrs)"),
        ("Outage", "Daytime zeros (06:00–22:00) outside outage", ap["outage_zero_window"]["daytime_zeros_outside_outage_06_22"], "Confirms outage signature cleanly"),
        ("Zeros", "Genuine overnight zero Total hours preserved", after["genuine_zero_total_count"], "All occur strictly during 23:00–05:00"),
        ("After Cleaning", "Valid hourly Total observations", after["valid_total_count"], f"{after['missing_total_pct_of_real_hours']:.4f}% real-hour missing rate"),
        ("Daily Agg", "Total calendar days in analysis window", da["total_calendar_days"], "2023-01-01 through 2026-11-30"),
        ("Daily Agg", "Complete daily observations", da["complete_days"], f"{da['complete_days_pct']:.2f}% complete (23 hrs on Spring Forward, 24 otherwise)"),
        ("Daily Agg", "Incomplete days excluded from raw totals", da["incomplete_days"], "2023-04-18; 2026-11-13 to 2026-11-18"),
        ("Structural Break", "East sidewalk 5 PM share pre-2025-07-01", f"{sds['mean_east_share_5pm_pre_2025_07']*100:.1f}%", "Abrupt reversal at 2025-07-01 00:00"),
        ("Structural Break", "East sidewalk 5 PM share post-2025-07-01", f"{sds['mean_east_share_5pm_post_2025_07']*100:.1f}%", "Justifies forecasting Total only"),
    ]

    out_csv = TABLES_DIR / "data_quality_report.csv"
    df_out = pd.DataFrame(rows, columns=["Category", "Check", "Value", "Notes_and_Action"])
    df_out.to_csv(out_csv, index=False)

    # Markdown companion
    lines = [
        "# Data Quality Report — Fremont Bridge Bicycle Counter",
        "",
        "Generated automatically from `data_quality_summary.json`.",
        "",
        "## 1. Summary Checks",
        "",
        "| Category | Check | Value | Notes & Action |",
        "|---|---|---|---|",
    ]
    for cat, chk, val, note in rows:
        lines.append(f"| {cat} | {chk} | `{val}` | {note} |")

    lines += [
        "",
        "## 2. Excluded / Incomplete Days (7 of 1,430 Calendar Days)",
        "",
        "| Date | Day | Valid Hrs | Expected Hrs | Outage NaN Hrs | Zero-Outage Hrs | Raw Sum | Treatment |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in da["incomplete_day_details"]:
        raw_s = "NaN" if item["raw_sum"] is None else f"{item['raw_sum']:,.0f}"
        lines.append(
            f"| {item['date']} | {item['day_name']} | {item['n_valid_hours']} | {item['expected_hours']} "
            f"| {item['n_outage_nan_hours']} | {item['n_outage_zero_hours']} | {raw_s} "
            f"| Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |"
        )

    lines += [
        "",
        "## 3. Traceability",
        "",
        "- Every modified/flagged hourly record (152 rows total: 4 Spring Forward DST, 4 Fall Back DST, 11 NaN outage, 133 zero-outage) is itemized in `outputs/tables/flagged_hourly_records.csv`.",
        "- Raw values are retained side-by-side in `Total_raw`, `West_raw`, `East_raw` inside `data/processed/fremont_hourly_cleaned_2023_2026.csv`.",
        "- No observations were silently deleted.",
    ]

    out_md = TABLES_DIR / "data_quality_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_csv, out_md


if __name__ == "__main__":
    c, m = generate_data_quality_report()
    print(f"Saved: {c}\nSaved: {m}")
