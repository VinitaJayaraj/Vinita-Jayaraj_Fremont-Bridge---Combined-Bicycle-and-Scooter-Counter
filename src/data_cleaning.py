"""Data inspection, validation, timezone/DST handling, missing-value treatment,
and daily aggregation for the Fremont Bridge Bicycle Counter dataset.

Strictly preserves raw values unchanged and documents every cleaning decision.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "fremont_bridge_bicycle_counter_raw.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

ANALYSIS_START = pd.Timestamp("2023-01-01 00:00:00")
ANALYSIS_END = pd.Timestamp("2026-11-30 23:00:00")

# Exact column names verified from the official City of Seattle CSV
COL_DATE = "Date"
COL_TOTAL_RAW = "Fremont Bridge Sidewalks, south of N 34th St Total"
COL_WEST_RAW = "Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk"
COL_EAST_RAW = "Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk"

SEATTLE_TZ = "America/Los_Angeles"


def load_raw_dataset(raw_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Load the unmodified official CSV preserving exact string values for auditing."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw CSV not found at {raw_path}. Run src/data_acquisition.py first."
        )
    # Use thousands=',' because Total contains comma-formatted values >= 1,000
    # (e.g., '1,071', '1,052', '1,097', '1,004' in the pre-2023 history).
    df = pd.read_csv(raw_path, thousands=",")
    expected_cols = [COL_DATE, COL_TOTAL_RAW, COL_WEST_RAW, COL_EAST_RAW]
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"Unexpected columns found: {list(df.columns)}\nExpected: {expected_cols}"
        )
    return df


def find_dst_dates(years: Tuple[int, ...] = (2023, 2024, 2025, 2026)) -> Dict[str, list]:
    """Compute US Pacific (Seattle) DST transition dates for given years.

    Spring Forward: second Sunday of March (02:00 AM does not exist; 23-hour day).
    Fall Back: first Sunday of November (01:00 AM occurs twice; 25-hour day).
    """
    spring_forward = []
    fall_back = []
    for yr in years:
        mar_sundays = pd.date_range(f"{yr}-03-01", f"{yr}-03-31", freq="W-SUN")
        nov_sundays = pd.date_range(f"{yr}-11-01", f"{yr}-11-30", freq="W-SUN")
        spring_forward.append(mar_sundays[1].normalize())
        fall_back.append(nov_sundays[0].normalize())
    return {"spring_forward": spring_forward, "fall_back": fall_back}


def inspect_full_dataset(df_raw: pd.DataFrame) -> Dict[str, object]:
    """Inspect the full unmodified dataset before restricting to 2023-01 to 2026-11."""
    dt = pd.to_datetime(df_raw[COL_DATE], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    total = df_raw[COL_TOTAL_RAW]
    west = df_raw[COL_WEST_RAW]
    east = df_raw[COL_EAST_RAW]
    both_valid = total.notna() & west.notna() & east.notna()
    sum_mismatch = int((total[both_valid] != (west[both_valid] + east[both_valid])).sum())

    return {
        "full_rows": int(len(df_raw)),
        "full_columns": int(df_raw.shape[1]),
        "column_names": list(df_raw.columns),
        "unparsed_dates": int(dt.isna().sum()),
        "earliest_timestamp": str(dt.min()),
        "latest_timestamp": str(dt.max()),
        "exact_duplicate_rows": int(df_raw.duplicated().sum()),
        "duplicate_timestamps": int(dt.duplicated().sum()),
        "missing_total_full": int(total.isna().sum()),
        "missing_west_full": int(west.isna().sum()),
        "missing_east_full": int(east.isna().sum()),
        "total_vs_sidewalks_mismatches_full": sum_mismatch,
        "rows_after_2026_11_30": int((dt > ANALYSIS_END).sum()),
        "rows_before_2023_01_01": int((dt < ANALYSIS_START).sum()),
        "rows_in_analysis_period": int(((dt >= ANALYSIS_START) & (dt <= ANALYSIS_END)).sum()),
    }


def detect_long_zero_outages(
    df: pd.DataFrame, min_consecutive_hours: int = 12
) -> pd.Series:
    """Identify prolonged runs of consecutive zero Total counts (sensor outage).

    Genuine overnight zeros occur singly or in short 2-3 hour late-night stretches
    (23:00-05:00). Runs of >=12 consecutive zeros necessarily include daytime hours
    and indicate a counter outage recorded as 0 rather than NaN.
    """
    is_zero = df["Total_raw"].eq(0)
    run_id = (is_zero != is_zero.shift(fill_value=False)).cumsum()
    run_lengths = is_zero.groupby(run_id).transform("sum")
    return is_zero & (run_lengths >= min_consecutive_hours)


def clean_hourly_dataset(
    df_raw: pd.DataFrame,
    start: pd.Timestamp = ANALYSIS_START,
    end: pd.Timestamp = ANALYSIS_END,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Filter to analysis period, audit anomalies, handle DST & outages cleanly.

    Returns
    -------
    df_clean : pd.DataFrame
        Hourly DataFrame indexed by naive local Seattle timestamp (Date_dt), with
        both raw (`*_raw`) and cleaned (`Total`, `West`, `East`) columns plus
        explicit `data_quality_flag` and calendar features.
    quality_summary : dict
        Structured before/after data quality statistics.
    """
    df = df_raw.copy()
    df["Date_dt"] = pd.to_datetime(df[COL_DATE], format="%m/%d/%Y %I:%M:%S %p", errors="raise")
    df = df.rename(
        columns={
            COL_TOTAL_RAW: "Total_raw",
            COL_WEST_RAW: "West_raw",
            COL_EAST_RAW: "East_raw",
        }
    )

    # Strictly filter to the historical analysis window (no leakage beyond cutoff)
    df = (
        df[(df["Date_dt"] >= start) & (df["Date_dt"] <= end)]
        .sort_values("Date_dt")
        .reset_index(drop=True)
    )

    # Confirm hourly grid completeness (naive local timestamps)
    expected_idx = pd.date_range(start, end, freq="h")
    missing_ts = expected_idx.difference(pd.DatetimeIndex(df["Date_dt"]))
    dup_exact = int(df[[COL_DATE, "Total_raw", "West_raw", "East_raw"]].duplicated().sum())
    dup_ts = int(df["Date_dt"].duplicated().sum())

    # Before-cleaning checks
    valid_both = df[["Total_raw", "West_raw", "East_raw"]].notna().all(axis=1)
    mismatches = int(
        (df.loc[valid_both, "Total_raw"] != df.loc[valid_both, "West_raw"] + df.loc[valid_both, "East_raw"]).sum()
    )
    negatives = {
        c: int((df[c] < 0).sum()) for c in ["Total_raw", "West_raw", "East_raw"]
    }
    non_integers = {
        c: int((df[c].dropna() % 1 != 0).sum()) for c in ["Total_raw", "West_raw", "East_raw"]
    }
    raw_missing_total = int(df["Total_raw"].isna().sum())
    raw_zero_total = int((df["Total_raw"] == 0).sum())

    # Classify DST dates
    years = tuple(range(start.year, end.year + 1))
    dst = find_dst_dates(years)
    sf_dates = {d.date() for d in dst["spring_forward"]}
    fb_dates = {d.date() for d in dst["fall_back"]}

    is_spring_forward_2am = df["Date_dt"].apply(
        lambda ts: (ts.date() in sf_dates) and (ts.hour == 2)
    )
    is_fall_back_1am = df["Date_dt"].apply(
        lambda ts: (ts.date() in fb_dates) and (ts.hour == 1)
    )
    is_raw_nan = df["Total_raw"].isna()
    is_nan_outage = is_raw_nan & (~is_spring_forward_2am)
    is_zero_outage = detect_long_zero_outages(df, min_consecutive_hours=12)

    # Check daytime zeros outside detected outages
    outside_daytime_zeros = int(
        (
            df["Total_raw"].eq(0)
            & (~is_zero_outage)
            & df["Date_dt"].dt.hour.between(6, 22)
        ).sum()
    )

    # Initialize cleaned columns preserving raw columns untouched
    df["Total"] = df["Total_raw"].astype(float)
    df["West"] = df["West_raw"].astype(float)
    df["East"] = df["East_raw"].astype(float)

    # Assign explicit quality flags (no silent deletion!)
    df["data_quality_flag"] = "valid"
    df.loc[is_fall_back_1am, "data_quality_flag"] = "dst_fall_back_combined_hour"
    df.loc[is_spring_forward_2am & is_raw_nan, "data_quality_flag"] = (
        "dst_spring_forward_nonexistent"
    )
    df.loc[is_nan_outage, "data_quality_flag"] = "sensor_outage_nan"
    df.loc[is_zero_outage, "data_quality_flag"] = "sensor_outage_zero"

    # Reclassify prolonged zero-outage readings as NaN so they are not treated as true zeros
    df.loc[is_zero_outage, ["Total", "West", "East"]] = np.nan

    # Add calendar metadata for EDA (never used as leakage)
    df["year"] = df["Date_dt"].dt.year
    df["month"] = df["Date_dt"].dt.month
    df["month_name"] = df["Date_dt"].dt.month_name()
    df["day"] = df["Date_dt"].dt.day
    df["dayofweek"] = df["Date_dt"].dt.dayofweek
    df["day_name"] = df["Date_dt"].dt.day_name()
    df["is_weekend"] = df["dayofweek"] >= 5
    df["hour"] = df["Date_dt"].dt.hour
    df["date"] = df["Date_dt"].dt.normalize()
    df["is_dst_spring_forward"] = df["Date_dt"].apply(lambda ts: ts.date() in sf_dates)
    df["is_dst_fall_back"] = df["Date_dt"].apply(lambda ts: ts.date() in fb_dates)

    # Record outage intervals for reporting
    outage_zero_dates = df.loc[is_zero_outage, "Date_dt"]
    outage_nan_dates = df.loc[is_nan_outage, "Date_dt"]

    # Check genuine zero-hour distribution
    genuine_zero_mask = df["Total"].eq(0)
    genuine_zero_hours = (
        df.loc[genuine_zero_mask, "hour"].value_counts().sort_index().to_dict()
    )

    # Check West vs East flip date (2025-07-01)
    pm5 = df[(df["hour"] == 17) & df["Total"].notna() & (df["Total"] > 0)].copy()
    pm5["east_share"] = pm5["East"] / pm5["Total"]
    pre_2025h2 = pm5[pm5["Date_dt"] < "2025-07-01"]["east_share"].mean()
    post_2025h2 = pm5[pm5["Date_dt"] >= "2025-07-01"]["east_share"].mean()

    df = df.set_index("Date_dt")

    # Note: boundary partial-hour check metadata
    nov12_23 = df.loc["2026-11-12 23:00:00", "Total"] if pd.Timestamp("2026-11-12 23:00:00") in df.index else None
    nov18_13 = df.loc["2026-11-18 13:00:00", "Total"] if pd.Timestamp("2026-11-18 13:00:00") in df.index else None

    quality_summary = {
        "analysis_start": str(start),
        "analysis_end": str(end),
        "total_hourly_rows": int(len(df)),
        "expected_naive_hourly_slots": int(len(expected_idx)),
        "missing_naive_hourly_timestamps": int(len(missing_ts)),
        "exact_duplicate_rows": dup_exact,
        "duplicate_timestamps": dup_ts,
        "total_vs_sidewalks_mismatches": mismatches,
        "negative_values": negatives,
        "non_integer_values": non_integers,
        "before_cleaning": {
            "missing_total_count": raw_missing_total,
            "missing_total_pct": round(100.0 * raw_missing_total / len(df), 4),
            "zero_total_count": raw_zero_total,
            "zero_total_pct": round(100.0 * raw_zero_total / len(df), 4),
            "min_total": float(df["Total_raw"].min()),
            "max_total": float(df["Total_raw"].max()),
        },
        "flag_counts": {k: int(v) for k, v in df["data_quality_flag"].value_counts().to_dict().items()},
        "dst_spring_forward_dates": [str(d.date()) for d in dst["spring_forward"]],
        "dst_fall_back_dates": [str(d.date()) for d in dst["fall_back"]],
        "outage_nan_window": {
            "count": int(is_nan_outage.sum()),
            "start": str(outage_nan_dates.min()) if len(outage_nan_dates) else None,
            "end": str(outage_nan_dates.max()) if len(outage_nan_dates) else None,
        },
        "outage_zero_window": {
            "count": int(is_zero_outage.sum()),
            "start": str(outage_zero_dates.min()) if len(outage_zero_dates) else None,
            "end": str(outage_zero_dates.max()) if len(outage_zero_dates) else None,
            "daytime_zeros_outside_outage_06_22": outside_daytime_zeros,
        },
        "after_cleaning": {
            "valid_total_count": int(df["Total"].notna().sum()),
            "missing_total_nan_excluding_dst": int((df["Total"].isna() & ~is_spring_forward_2am.values).sum()),
            "missing_total_nan_including_dst": int(df["Total"].isna().sum()),
            "missing_total_pct_of_real_hours": round(
                100.0
                * (df["Total"].isna() & ~is_spring_forward_2am.values).sum()
                / (len(df) - is_spring_forward_2am.sum()),
                4,
            ),
            "genuine_zero_total_count": int(genuine_zero_mask.sum()),
            "genuine_zero_hour_distribution": {str(k): int(v) for k, v in genuine_zero_hours.items()},
            "min_total": float(df["Total"].min()),
            "max_total": float(df["Total"].max()),
        },
        "sidewalk_direction_shift": {
            "transition_timestamp": "2025-07-01 00:00:00",
            "mean_east_share_5pm_pre_2025_07": round(float(pre_2025h2), 4),
            "mean_east_share_5pm_post_2025_07": round(float(post_2025h2), 4),
        },
        "boundary_notes": {
            "2026-11-12_23h_total": None if nov12_23 is None else float(nov12_23),
            "2026-11-18_13h_total": None if nov18_13 is None else float(nov18_13),
        },
    }

    return df, quality_summary


def aggregate_daily(df_hourly: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Aggregate cleaned hourly Total observations to daily totals with strict completeness rules.

    Completeness rule:
    - Spring Forward DST Sundays have 23 real physical hours; all 23 valid = complete day.
    - All other days have 24 expected timestamp rows (Fall Back combines 25 physical hours
      into 24 rows); all 24 valid = complete day.
    - Days with any outage NaN hour (including sensor_outage_zero reclassified to NaN) are
      marked `is_complete_day = False` and receive `Total = NaN` so partial days are never
      mistaken for low-traffic days.
    """
    daily_raw_sum = df_hourly["Total_raw"].resample("D").sum(min_count=1)
    daily_clean_sum = df_hourly["Total"].resample("D").sum(min_count=1)
    n_valid = df_hourly["Total"].resample("D").count()
    n_raw_rows = df_hourly["Total_raw"].resample("D").size()
    n_sf_nonexistent = (
        df_hourly["data_quality_flag"]
        .eq("dst_spring_forward_nonexistent")
        .resample("D")
        .sum()
    )
    n_outage_nan = (
        df_hourly["data_quality_flag"]
        .eq("sensor_outage_nan")
        .resample("D")
        .sum()
    )
    n_outage_zero = (
        df_hourly["data_quality_flag"]
        .eq("sensor_outage_zero")
        .resample("D")
        .sum()
    )
    n_genuine_zero = df_hourly["Total"].eq(0).resample("D").sum()
    is_fb = df_hourly["is_dst_fall_back"].resample("D").max().astype(bool)
    is_sf = df_hourly["is_dst_spring_forward"].resample("D").max().astype(bool)

    expected_hours = n_raw_rows - n_sf_nonexistent
    is_complete = n_valid == expected_hours

    daily = pd.DataFrame(
        {
            "Total_raw_sum": daily_raw_sum,
            "Total_observed_sum": daily_clean_sum,
            "Total": daily_clean_sum.where(is_complete, np.nan),
            "n_rows": n_raw_rows,
            "expected_hours": expected_hours,
            "n_valid_hours": n_valid,
            "n_outage_nan_hours": n_outage_nan,
            "n_outage_zero_hours": n_outage_zero,
            "n_genuine_zero_hours": n_genuine_zero,
            "is_dst_spring_forward": is_sf,
            "is_dst_fall_back": is_fb,
            "is_complete_day": is_complete,
        }
    )
    daily.index.name = "Date"
    daily["year"] = daily.index.year
    daily["month"] = daily.index.month
    daily["month_name"] = daily.index.month_name()
    daily["dayofweek"] = daily.index.dayofweek
    daily["day_name"] = daily.index.day_name()
    daily["is_weekend"] = daily["dayofweek"] >= 5

    incomplete = daily[~daily["is_complete_day"]]
    agg_summary = {
        "total_calendar_days": int(len(daily)),
        "complete_days": int(is_complete.sum()),
        "incomplete_days": int((~is_complete).sum()),
        "complete_days_pct": round(100.0 * is_complete.sum() / len(daily), 4),
        "incomplete_day_details": [
            {
                "date": str(idx.date()),
                "day_name": row["day_name"],
                "n_valid_hours": int(row["n_valid_hours"]),
                "expected_hours": int(row["expected_hours"]),
                "n_outage_nan_hours": int(row["n_outage_nan_hours"]),
                "n_outage_zero_hours": int(row["n_outage_zero_hours"]),
                "raw_sum": float(row["Total_raw_sum"]) if pd.notna(row["Total_raw_sum"]) else None,
            }
            for idx, row in incomplete.iterrows()
        ],
        "daily_total_min_complete": float(daily["Total"].min()),
        "daily_total_max_complete": float(daily["Total"].max()),
        "daily_total_mean_complete": round(float(daily["Total"].mean()), 2),
        "daily_total_median_complete": float(daily["Total"].median()),
    }
    return daily, agg_summary


def causal_weekday_impute(series: pd.Series, window_weeks: int = 4) -> Tuple[pd.Series, pd.Series]:
    """Impute missing daily values strictly causally using preceding same-weekday medians.

    For any missing day t, uses up to `window_weeks` most recent valid observations
    on the same weekday strictly BEFORE t. No future values ever enter imputation,
    guaranteeing zero data leakage in rolling-origin forecasting validation.

    Returns (imputed_series, was_imputed_mask).
    """
    s = series.copy().astype(float)
    was_imputed = pd.Series(False, index=s.index)
    for pos in range(len(s)):
        if pd.isna(s.iloc[pos]):
            # Look strictly backward at lags 7, 14, 21, ..., 7*window_weeks
            candidates = []
            for k in range(1, window_weeks + 1):
                lag_pos = pos - 7 * k
                if lag_pos >= 0 and pd.notna(series.iloc[lag_pos]):
                    candidates.append(series.iloc[lag_pos])
            if not candidates:
                # Fallback to preceding valid values strictly before pos
                prev_valid = s.iloc[:pos].dropna()
                candidates = prev_valid.tail(7).tolist()
            if candidates:
                s.iloc[pos] = float(np.median(candidates))
                was_imputed.iloc[pos] = True
    return s, was_imputed


def run_cleaning_pipeline(save_outputs: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Execute full load -> inspect -> clean -> aggregate pipeline and persist outputs."""
    df_raw = load_raw_dataset()
    full_info = inspect_full_dataset(df_raw)
    df_hourly, quality_summary = clean_hourly_dataset(df_raw)
    df_daily, agg_summary = aggregate_daily(df_hourly)

    # Create a full-period causal-imputed column solely for model fitting reference
    # (EDA uses df_daily['Total'] with NaNs preserved!).
    df_daily["Total_imputed_causal"], df_daily["is_imputed"] = causal_weekday_impute(
        df_daily["Total"], window_weeks=4
    )

    combined_report = {
        "full_dataset_inspection": full_info,
        "analysis_period_quality": quality_summary,
        "daily_aggregation": agg_summary,
    }

    if save_outputs:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)

        df_hourly.to_csv(PROCESSED_DIR / "fremont_hourly_cleaned_2023_2026.csv")
        df_daily.to_csv(PROCESSED_DIR / "fremont_daily_total_2023_2026.csv")

        with open(TABLES_DIR / "data_quality_summary.json", "w", encoding="utf-8") as f:
            json.dump(combined_report, f, indent=2)

        # Tabular summary for reports/notebooks
        summary_rows = [
            ("Raw full dataset rows", full_info["full_rows"]),
            ("Raw full dataset columns", full_info["full_columns"]),
            ("Full dataset earliest timestamp", full_info["earliest_timestamp"]),
            ("Full dataset latest timestamp", full_info["latest_timestamp"]),
            ("Analysis window", f"{ANALYSIS_START.date()} to {ANALYSIS_END.date()}"),
            ("Hourly rows in analysis window", quality_summary["total_hourly_rows"]),
            ("Expected naive hourly slots", quality_summary["expected_naive_hourly_slots"]),
            ("Missing naive hourly timestamps", quality_summary["missing_naive_hourly_timestamps"]),
            ("Exact duplicate rows", quality_summary["exact_duplicate_rows"]),
            ("Duplicate timestamps", quality_summary["duplicate_timestamps"]),
            ("Total != West + East mismatches", quality_summary["total_vs_sidewalks_mismatches"]),
            ("Raw missing Total values (incl. 4 DST 02:00 AM)", quality_summary["before_cleaning"]["missing_total_count"]),
            ("DST Spring Forward non-existent 02:00 AM rows", quality_summary["flag_counts"].get("dst_spring_forward_nonexistent", 0)),
            ("DST Fall Back combined 01:00 AM rows", quality_summary["flag_counts"].get("dst_fall_back_combined_hour", 0)),
            ("Sensor outage NaN hours (2023-04-18 00-10)", quality_summary["outage_nan_window"]["count"]),
            ("Sensor outage zero hours (2026-11-13 00 to 11-18 12)", quality_summary["outage_zero_window"]["count"]),
            ("Genuine overnight zero Total hours preserved", quality_summary["after_cleaning"]["genuine_zero_total_count"]),
            ("Calendar days in analysis window", agg_summary["total_calendar_days"]),
            ("Complete valid daily observations", agg_summary["complete_days"]),
            ("Incomplete outage days (set to NaN)", agg_summary["incomplete_days"]),
            ("Data completeness (daily %)", f"{agg_summary['complete_days_pct']:.2f}%"),
        ]
        pd.DataFrame(summary_rows, columns=["Metric", "Value"]).to_csv(
            TABLES_DIR / "data_quality_summary.csv", index=False
        )

        # Save detailed flagged rows table
        flagged = df_hourly[df_hourly["data_quality_flag"] != "valid"][
            ["Date", "Total_raw", "West_raw", "East_raw", "Total", "data_quality_flag"]
        ]
        flagged.to_csv(TABLES_DIR / "flagged_hourly_records.csv")

    return df_hourly, df_daily, combined_report


if __name__ == "__main__":
    hourly, daily, report = run_cleaning_pipeline(save_outputs=True)
    print(f"Cleaned hourly shape: {hourly.shape}")
    print(f"Daily shape: {daily.shape}")
    print(f"Complete days: {report['daily_aggregation']['complete_days']} / {report['daily_aggregation']['total_calendar_days']}")
    print("Incomplete days:")
    for item in report["daily_aggregation"]["incomplete_day_details"]:
        print(" ", item)
    print("Saved processed datasets and quality summaries.")
