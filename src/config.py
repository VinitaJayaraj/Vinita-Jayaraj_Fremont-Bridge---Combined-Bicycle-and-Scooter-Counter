"""Centralized configuration for the Fremont Bridge Bicycle Counter project.

All paths, official endpoints, temporal cutoffs, forecasting parameters,
random seeds, and visual styling constants are defined here to ensure
consistency and reproducibility across scripts, notebooks, and reports.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
TABLES_DIR = OUTPUTS_DIR / "tables"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"
OUT_REPORTS_DIR = OUTPUTS_DIR / "reports"
MIRROR_REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Raw & processed files
RAW_FILENAME = "fremont_bridge_bicycle_counter_raw.csv"
RAW_CSV_PATH = RAW_DIR / RAW_FILENAME
METADATA_PATH = RAW_DIR / "dataset_metadata.json"
HOURLY_CLEAN_PATH = PROCESSED_DIR / "fremont_hourly_cleaned_2023_2026.csv"
DAILY_TOTAL_PATH = PROCESSED_DIR / "fremont_daily_total_2023_2026.csv"

# Official City of Seattle Open Data source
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
GITHUB_REPO_URL = (
    "https://github.com/VinitaJayaraj/"
    "Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter"
)

# Verified raw CSV column names
COL_DATE = "Date"
COL_TOTAL_RAW = "Fremont Bridge Sidewalks, south of N 34th St Total"
COL_WEST_RAW = "Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk"
COL_EAST_RAW = "Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk"

# Temporal boundaries & strict historical cutoff
SEATTLE_TZ = "America/Los_Angeles"
ANALYSIS_START = pd.Timestamp("2023-01-01 00:00:00")
ANALYSIS_END = pd.Timestamp("2026-11-30 23:00:00")
CUTOFF_DATE = pd.Timestamp("2026-11-30")
FORECAST_START = pd.Timestamp("2026-12-01")
FORECAST_END = pd.Timestamp("2026-12-07")

# Forecasting parameters
DAILY_HORIZON = 7
DAILY_SEASONAL_PERIOD = 7
DAILY_VALIDATION_FOLDS = 8
CAUSAL_IMPUTE_WEEKS = 4
HOURLY_HORIZON = 168
HOURLY_SEASONAL_PERIOD = 168
HOURLY_VALIDATION_FOLDS = 4
RANDOM_SEED = 42

# Consistent visual design palette & export settings
COLOR_PRIMARY = "#1B4F72"
COLOR_SECONDARY = "#2E86C1"
COLOR_ACCENT = "#D35400"
COLOR_TEAL = "#148F77"
COLOR_MUTED = "#7F8C8D"
CHART_DPI = 220

# Data-quality thresholds
MIN_ZERO_OUTAGE_HOURS = 12
