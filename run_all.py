"""End-to-end reproducible runner for the Fremont Bridge Bicycle Counter project.

Executes the full analytical workflow in sequence:
  1. Data acquisition (or validates existing unmodified raw CSV)
  2. Data inspection, validation, DST handling, cleaning & daily aggregation
  3. Standalone data-quality report generation (CSV + Markdown)
  4. Exploratory data analysis & visualizations
  5. Daily time-series diagnostics, modeling, rolling validation & 7-day forecast
  6. Strengthened cross-fold variability, horizon error & residual diagnostics
  7. Optional hourly forecasting (168-hour horizon)
  8. 2-page PDF report generation (Insights & Technical Forecasting reports)
  9. Reproducible notebook execution (optional via --skip-notebooks)
 10. Independent final quality-control verification & checklist

Usage:
    python run_all.py
    python run_all.py --skip-download --skip-notebooks
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from config import RANDOM_SEED, RAW_CSV_PATH  # noqa: E402


def set_reproducible_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def run_step(step_num: int, label: str, func) -> None:
    t0 = time.perf_counter()
    print(f"\n[{step_num}] {label} ...")
    func()
    print(f"    Completed in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Fremont Bridge Data Science pipeline end-to-end.")
    parser.add_argument("--skip-download", action="store_true", help="Reuse existing verified raw CSV instead of downloading.")
    parser.add_argument("--skip-optional", action="store_true", help="Skip optional 168-hour forecasting stretch.")
    parser.add_argument("--skip-notebooks", action="store_true", help="Skip re-executing Jupyter notebooks.")
    args = parser.parse_args()

    set_reproducible_seeds(RANDOM_SEED)
    print(f"=== Fremont Bridge Bicycle Counter Pipeline (seed={RANDOM_SEED}) ===")

    # 1. Data acquisition / validation
    def step_acquire():
        from data_acquisition import download_csv, save_metadata, validate_csv_content

        if args.skip_download and RAW_CSV_PATH.exists():
            val = validate_csv_content(RAW_CSV_PATH)
            print(f"    Verified existing raw CSV: {val['row_count']:,} rows × {val['column_count']} cols")
        else:
            out_path, used_url, val = download_csv(output_path=RAW_CSV_PATH)
            save_metadata(source_url=used_url, validation=val, output_path=out_path)

    run_step(1, "Data acquisition & raw CSV validation", step_acquire)

    # 2. Cleaning, DST, missing values & daily aggregation
    def step_clean():
        from data_cleaning import run_cleaning_pipeline

        hourly, daily, rep = run_cleaning_pipeline(save_outputs=True)
        print(
            f"    Hourly: {hourly.shape} | Daily: {daily.shape} | "
            f"Complete days: {rep['daily_aggregation']['complete_days']}/{rep['daily_aggregation']['total_calendar_days']}"
        )

    run_step(2, "Data validation, DST handling, cleaning & daily aggregation", step_clean)

    # 3. Standalone data-quality report
    def step_dq_report():
        from data_quality_report import generate_data_quality_report

        c_path, m_path = generate_data_quality_report()
        print(f"    Generated: {c_path.name}, {m_path.name}")

    run_step(3, "Standalone data-quality report (CSV & Markdown)", step_dq_report)

    # 4. Exploratory Data Analysis
    def step_eda():
        from exploratory_analysis import run_eda

        eda = run_eda(save_outputs=True)
        print(f"    Total crossings (complete days): {eda['total_crossings_complete_days']:,}")

    run_step(4, "Exploratory data analysis & visualizations", step_eda)

    # 5. Daily forecasting & rolling validation
    def step_forecast():
        from forecasting import run_forecasting_pipeline

        res = run_forecasting_pipeline(save_outputs=True)
        print(f"    Selected daily model: {res['selected_model']}")

    run_step(5, "Daily forecasting, rolling-origin validation & 7-day forecast", step_forecast)

    # 6. Cross-fold variability & residual diagnostics
    def step_diag():
        from forecasting_diagnostics import run_enhanced_diagnostics

        run_enhanced_diagnostics()

    run_step(6, "Cross-fold variability, horizon error & residual diagnostics", step_diag)

    # 7. Optional hourly forecasting
    if not args.skip_optional:
        def step_hourly():
            from optional_hourly_forecasting import run_hourly_forecasting

            res = run_hourly_forecasting(save_outputs=True)
            print(f"    Selected hourly model: {res['selected_model']}")

        run_step(7, "Optional hourly forecasting (168-hour horizon)", step_hourly)

    # 8. PDF report generation
    def step_reports():
        from generate_reports import (
            build_insights_report,
            build_technical_forecast_report,
            verify_pdf_pages,
        )

        p1 = build_insights_report()
        p2 = build_technical_forecast_report()
        assert verify_pdf_pages(p1) <= 2, "insights_report.pdf exceeded 2 pages"
        assert verify_pdf_pages(p2) <= 2, "technical_forecasting_report.pdf exceeded 2 pages"

    run_step(8, "2-page PDF report generation (Insights & Technical)", step_reports)

    # 9. Notebooks
    if not args.skip_notebooks:
        def step_nbs():
            from build_notebooks import main as build_all_nbs

            build_all_nbs()

        run_step(9, "Build & execute all four Jupyter notebooks", step_nbs)

    # 10. Independent QA verification
    def step_qa():
        from verify_project import run_qa_checks

        results = run_qa_checks()
        failed = [r for r in results if not r[1]]
        if failed:
            for name, _, detail in failed:
                print(f"    [FAIL] {name}: {detail}")
            raise RuntimeError(f"{len(failed)} QA check(s) failed!")
        print(f"    All {len(results)} QA checks passed!")

    run_step(10, "Independent QA verification & checklist", step_qa)
    print("\n=== Pipeline completed cleanly! ===")


if __name__ == "__main__":
    main()
