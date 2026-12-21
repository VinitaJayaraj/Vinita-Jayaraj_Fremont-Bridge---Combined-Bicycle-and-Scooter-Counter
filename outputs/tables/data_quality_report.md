# Data Quality Report — Fremont Bridge Bicycle Counter

Generated automatically from `data_quality_summary.json`.

## 1. Summary Checks

| Category | Check | Value | Notes & Action |
|---|---|---|---|
| Raw Source | Original row count (2012–2026) | `124139` | Preserved unmodified in data/raw/ |
| Raw Source | Original column count | `4` | Date, Total, West Sidewalk, East Sidewalk |
| Raw Source | Earliest timestamp | `2012-10-02 13:00:00` | Full dataset start |
| Raw Source | Latest timestamp | `2026-11-30 23:00:00` | Matches strict cutoff (no Dec 2026 rows) |
| Raw Source | Rows before 2023-01-01 (excluded) | `89819` | Outside requested analysis period |
| Raw Source | Rows after 2026-11-30 (excluded) | `0` | Strict leakage prevention cutoff |
| Filtering | Filtered row count (2023-01 to 2026-11) | `34320` | 34,320 naive hourly slots expected |
| Completeness | Missing naive hourly timestamps | `0` | Complete hourly grid present |
| Integrity | Exact duplicate rows | `0` | None found |
| Integrity | Duplicate timestamps | `0` | None found (Fall Back combines 01:00 AM) |
| Integrity | Total != West + East mismatches | `0` | Exact arithmetic reconciliation |
| Integrity | Negative bicycle counts (Total/West/East) | `0` | None found |
| Integrity | Non-integer counts (Total/West/East) | `0` | All counts are whole integers |
| Missingness | Raw missing Total values (before cleaning) | `15` | 0.0437% of 34,320 rows |
| DST | Spring Forward non-existent 02:00 AM rows | `4` | 2023-03-12, 2024-03-10, 2025-03-09, 2026-03-08 (23-hr complete days) |
| DST | Fall Back combined 01:00 AM rows | `4` | 2023-11-05, 2024-11-03, 2025-11-02, 2026-11-01 (retained intact) |
| Outage | Sensor outage NaN hours | `11` | 2023-04-18 00:00:00 to 2023-04-18 10:00:00 |
| Outage | Sensor outage zero-logged hours reclassified to NaN | `133` | 2026-11-13 00:00:00 to 2026-11-18 12:00:00 (76 daytime hrs) |
| Outage | Daytime zeros (06:00–22:00) outside outage | `0` | Confirms outage signature cleanly |
| Zeros | Genuine overnight zero Total hours preserved | `352` | All occur strictly during 23:00–05:00 |
| After Cleaning | Valid hourly Total observations | `34172` | 0.4196% real-hour missing rate |
| Daily Agg | Total calendar days in analysis window | `1430` | 2023-01-01 through 2026-11-30 |
| Daily Agg | Complete daily observations | `1423` | 99.51% complete (23 hrs on Spring Forward, 24 otherwise) |
| Daily Agg | Incomplete days excluded from raw totals | `7` | 2023-04-18; 2026-11-13 to 2026-11-18 |
| Structural Break | East sidewalk 5 PM share pre-2025-07-01 | `31.2%` | Abrupt reversal at 2025-07-01 00:00 |
| Structural Break | East sidewalk 5 PM share post-2025-07-01 | `74.1%` | Justifies forecasting Total only |

## 2. Excluded / Incomplete Days (7 of 1,430 Calendar Days)

| Date | Day | Valid Hrs | Expected Hrs | Outage NaN Hrs | Zero-Outage Hrs | Raw Sum | Treatment |
|---|---|---:|---:|---:|---:|---:|---|
| 2023-04-18 | Tuesday | 13 | 24 | 11 | 0 | 1,215 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |
| 2026-11-13 | Friday | 0 | 24 | 0 | 24 | 0 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |
| 2026-11-14 | Saturday | 0 | 24 | 0 | 24 | 0 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |
| 2026-11-15 | Sunday | 0 | 24 | 0 | 24 | 0 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |
| 2026-11-16 | Monday | 0 | 24 | 0 | 24 | 0 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |
| 2026-11-17 | Tuesday | 0 | 24 | 0 | 24 | 0 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |
| 2026-11-18 | Wednesday | 11 | 24 | 0 | 13 | 1,693 | Daily Total set to `NaN`; causal lag-7/14/21/28 median in training only; excluded from validation scoring |

## 3. Traceability

- Every modified/flagged hourly record (152 rows total: 4 Spring Forward DST, 4 Fall Back DST, 11 NaN outage, 133 zero-outage) is itemized in `outputs/tables/flagged_hourly_records.csv`.
- Raw values are retained side-by-side in `Total_raw`, `West_raw`, `East_raw` inside `data/processed/fremont_hourly_cleaned_2023_2026.csv`.
- No observations were silently deleted.