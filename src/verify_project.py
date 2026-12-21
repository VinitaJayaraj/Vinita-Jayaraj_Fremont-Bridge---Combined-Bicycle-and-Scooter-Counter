"""Independent QA verification script for the Fremont Bridge project.

Executes programmatic assertions covering data integrity, historical cutoff,
leakage prevention, Seasonal Naive exact formula, forecast bounds, PDF page
limits, notebook execution errors, and deliverable completeness, then saves
outputs/tables/qa_checklist.md.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import nbformat
import numpy as np
import pandas as pd
from pypdf import PdfReader

from config import (
    CHARTS_DIR,
    CUTOFF_DATE,
    DAILY_TOTAL_PATH,
    FORECASTS_DIR,
    HOURLY_CLEAN_PATH,
    METADATA_PATH,
    MIRROR_REPORTS_DIR,
    NOTEBOOKS_DIR,
    OUT_REPORTS_DIR,
    PROJECT_ROOT,
    RAW_CSV_PATH,
    TABLES_DIR,
)


def run_qa_checks() -> List[Tuple[str, bool, str]]:
    checks: List[Tuple[str, bool, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append((name, bool(passed), detail))

    # 1. Raw file unchanged (SHA-256)
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    raw_sha = hashlib.sha256(RAW_CSV_PATH.read_bytes()).hexdigest()
    add(
        "Raw official CSV preserved unmodified (SHA-256)",
        raw_sha == meta["validation"]["sha256"],
        f"{meta['validation']['row_count']:,} rows × {meta['validation']['column_count']} cols; sha256={raw_sha[:12]}...",
    )

    # 2. Required source files & documentation
    required_files = [
        "requirements.txt",
        "README.md",
        "run_all.py",
        ".gitignore",
        "src/config.py",
        "src/data_acquisition.py",
        "src/data_cleaning.py",
        "src/data_quality_report.py",
        "src/exploratory_analysis.py",
        "src/forecasting.py",
        "src/forecasting_diagnostics.py",
        "src/evaluation.py",
        "src/optional_hourly_forecasting.py",
        "src/generate_reports.py",
        "src/build_notebooks.py",
        "src/verify_project.py",
        "outputs/tables/data_quality_report.csv",
        "outputs/tables/data_quality_report.md",
        "outputs/tables/daily_model_comparison.csv",
        "outputs/tables/daily_model_fold_variability.csv",
        "outputs/tables/daily_horizon_error_profile.csv",
        "outputs/tables/daily_residual_diagnostics.json",
        "outputs/forecasts/daily_forecast.csv",
        "outputs/forecasts/hourly_forecast_dec2026.csv",
    ]
    missing = [f for f in required_files if not (PROJECT_ROOT / f).exists()]
    add("All required source & output files exist", len(missing) == 0, f"Missing: {missing or 'None'}")

    # 3. Historical cutoff & no future data leakage
    hourly = pd.read_csv(HOURLY_CLEAN_PATH, index_col="Date_dt", parse_dates=True)
    daily = pd.read_csv(DAILY_TOTAL_PATH, index_col="Date", parse_dates=True)
    add(
        "Historical cutoff <= 2026-11-30 (hourly & daily)",
        hourly.index.max().date() <= CUTOFF_DATE.date() and daily.index.max().date() <= CUTOFF_DATE.date(),
        f"hourly_max={hourly.index.max()}, daily_max={daily.index.max().date()}",
    )

    # 4. Data-quality checks
    dq = json.loads((TABLES_DIR / "data_quality_summary.json").read_text(encoding="utf-8"))
    add(
        "Zero duplicate timestamps & zero Total != West+East mismatches",
        dq["analysis_period_quality"]["duplicate_timestamps"] == 0
        and dq["analysis_period_quality"]["total_vs_sidewalks_mismatches"] == 0,
        f"complete_days={dq['daily_aggregation']['complete_days']}/{dq['daily_aggregation']['total_calendar_days']}",
    )

    # 5. Forecast CSV exact 7 dates, finite, non-negative, valid intervals
    fc = pd.read_csv(FORECASTS_DIR / "daily_forecast.csv")
    expected_dates = [f"2026-12-0{d}" for d in range(1, 8)]
    add(
        "Exactly 7 forecast dates (2026-12-01 to 2026-12-07)",
        len(fc) == 7 and list(fc["Forecast_Date"]) == expected_dates,
        f"dates={list(fc['Forecast_Date'])}",
    )
    add(
        "Daily predictions finite, non-negative & inside [Lower, Upper]",
        bool(
            np.all(np.isfinite(fc["Predicted_Total"]))
            and (fc["Predicted_Total"] >= 0).all()
            and (fc["Lower_Interval"] <= fc["Predicted_Total"]).all()
            and (fc["Upper_Interval"] >= fc["Predicted_Total"]).all()
        ),
        f"7-day total={int(fc['Predicted_Total'].sum()):,}, range=[{int(fc['Predicted_Total'].min()):,}, {int(fc['Predicted_Total'].max()):,}]",
    )

    # 6. Seasonal Naive exact lag-7 verification
    nov_actuals = daily.loc["2026-11-24":"2026-11-30", "Total"].astype(int).tolist()
    add(
        "Seasonal Naive baseline matches actual Nov 24–30 exactly",
        fc["Seasonal_Naive_Prediction"].tolist() == nov_actuals,
        f"expected={nov_actuals}, actual={fc['Seasonal_Naive_Prediction'].tolist()}",
    )

    # 7. Univariate target check in forecasting.py (no East/West predictors)
    fc_code = (PROJECT_ROOT / "src" / "forecasting.py").read_text(encoding="utf-8")
    uses_sidewalks = any(tok in fc_code for tok in ['daily["West"]', 'daily["East"]', "daily['West']", "daily['East']"])
    add("Forecasting uses Total series only (no East/West predictors)", not uses_sidewalks, "Verified in src/forecasting.py")

    # 8. Optional hourly forecast check (168 rows, non-negative)
    hfc = pd.read_csv(FORECASTS_DIR / "hourly_forecast_dec2026.csv")
    add(
        "Hourly stretch forecast has 168 finite non-negative rows",
        len(hfc) == 168 and bool(np.all(np.isfinite(hfc["Predicted_Total"])) and (hfc["Predicted_Total"] >= 0).all()),
        f"shape={hfc.shape}, model={hfc['Selected_Model'].iloc[0]}",
    )

    # 9. PDF page limits & text reconciliation against CSV
    for pdf_name in ["insights_report.pdf", "technical_forecasting_report.pdf"]:
        p_out = OUT_REPORTS_DIR / pdf_name
        p_mir = MIRROR_REPORTS_DIR / pdf_name
        n_out = len(PdfReader(str(p_out)).pages)
        n_mir = len(PdfReader(str(p_mir)).pages)
        add(
            f"{pdf_name} <= 2 pages (outputs/reports & reports mirror)",
            1 <= n_out <= 2 and n_out == n_mir,
            f"outputs={n_out}p, mirror={n_mir}p, size={p_out.stat().st_size:,} bytes",
        )

    tech_text = "\n".join(p.extract_text() for p in PdfReader(str(OUT_REPORTS_DIR / "technical_forecasting_report.pdf")).pages)
    total_str = f"{int(fc['Predicted_Total'].sum()):,}"
    add(
        "Technical report PDF matches daily_forecast.csv 7-day total",
        total_str in tech_text and str(fc["Selected_Model"].iloc[0]) in tech_text,
        f"Verified total={total_str} & model={fc['Selected_Model'].iloc[0]} in PDF text",
    )

    # 10. Notebooks executed cleanly with zero errors
    nb_files = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
    nb_errs = []
    for np_path in nb_files:
        nb = nbformat.read(np_path, as_version=4)
        for c in nb.cells:
            if c.cell_type == "code":
                for o in c.get("outputs", []):
                    if o.get("output_type") == "error":
                        nb_errs.append(f"{np_path.name}: {o.get('ename')}")
    add(
        "All 4 Jupyter notebooks present with zero execution errors",
        len(nb_files) == 4 and len(nb_errs) == 0,
        f"{len(nb_files)} notebooks checked; errors={nb_errs or '0'}",
    )

    # 11. Charts count
    charts = sorted(CHARTS_DIR.glob("*.png"))
    add("High-resolution charts generated in outputs/charts/", len(charts) >= 17, f"{len(charts)} PNG charts saved")

    # Save QA checklist Markdown
    lines = [
        "# Final Quality-Control Checklist — Fremont Bridge Project",
        "",
        f"Verified at (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "| # | Verification Check | Status | Evidence |",
        "|---:|---|---|---|",
    ]
    for i, (name, passed, detail) in enumerate(checks, start=1):
        status = "PASS" if passed else "FAIL"
        lines.append(f"| {i} | {name} | **{status}** | {detail} |")

    all_pass = all(p for _, p, _ in checks)
    lines += [
        "",
        f"**Overall Result:** {'ALL CHECKS PASSED' if all_pass else 'ONE OR MORE CHECKS FAILED'} "
        f"({sum(p for _, p, _ in checks)}/{len(checks)} passed).",
    ]
    out_md = TABLES_DIR / "qa_checklist.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return checks


if __name__ == "__main__":
    results = run_qa_checks()
    for name, passed, detail in results:
        tag = "PASS" if passed else "FAIL"
        print(f"[{tag}] {name} -- {detail}")
    failed = [r for r in results if not r[1]]
    if failed:
        raise SystemExit(1)
    print(f"\nAll {len(results)} independent QA checks passed!")
