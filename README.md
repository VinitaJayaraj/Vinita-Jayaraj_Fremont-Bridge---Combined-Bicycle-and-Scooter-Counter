# Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter

Exploratory Data Analysis and Time Series Forecasting of Fremont Bridge bicycle crossings using Python, featuring data cleaning, statistical insights, seasonal-naive benchmarking, and predictive modelling.

## Quick Review & Download (Reports & Forecasts)

Both 2-page reports are placed right at the repository root for instant review on the front page:

| Deliverable | View on GitHub | Direct Download |
|---|---|---|
| **Task 1 — Insights Report PDF (2 pages)** | [insights_report.pdf](insights_report.pdf) | [Download PDF](https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter/raw/main/insights_report.pdf) |
| **Task 2 — Technical Forecasting Report PDF (2 pages)** | [technical_forecasting_report.pdf](technical_forecasting_report.pdf) | [Download PDF](https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter/raw/main/technical_forecasting_report.pdf) |
| **Final 7-Day Daily Forecast (`2026-12-01`–`07`)** | [daily_forecast.csv](outputs/forecasts/daily_forecast.csv) | [Download CSV](https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter/raw/main/outputs/forecasts/daily_forecast.csv) |
| **Optional 168-Hour Hourly Forecast** | [hourly_forecast_dec2026.csv](outputs/forecasts/hourly_forecast_dec2026.csv) | [Download CSV](https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter/raw/main/outputs/forecasts/hourly_forecast_dec2026.csv) |
| **Data-Quality Audit Report** | [data_quality_report.md](outputs/tables/data_quality_report.md) | [Download CSV](https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter/raw/main/outputs/tables/data_quality_report.csv) |

*(Mirror copies of both PDFs are also kept inside `reports/` and `outputs/reports/`.)*

## Why These Algorithms & Methods Were Chosen

Because observations are **chronologically dependent** (lag-1 autocorrelation `r₁ = 0.768`; weekly lag `r₇ = 0.758`, `r₁₄ = 0.746`, `r₂₁ = 0.726`) and the task allows **only the univariate `Total` column**, this problem requires **time-series forecasting** rather than random train/test splits or plain cross-sectional regression (which would cause look-ahead data leakage).

| Algorithm / Method | Why It Was Chosen | Key Result & Decision |
|---|---|---|
| **`SARIMA(0,1,1)(0,1,1,7)`** | Parsimonious weekly "airline" model: combines first + seasonal differencing (ADF `−2.31 → −14.63`, `p < 0.001`) with 2 moving-average terms to smooth shocks while capturing `s = 7` seasonality. | **Selected (Daily)** — Best primary 8-fold accuracy: **RMSE `740.78`**, **MAE `524.56`**, **WAPE `17.21%`** (**−23.4% RMSE vs. baseline**); avoids copying Thanksgiving (`765`) onto Dec 3. |
| **`Seasonal Naive (Lag 7)`** | Mandatory benchmark (`F(t) = Y(t − 7)`): every complex model must beat *"same weekday last week"* to justify its complexity. | **Baseline** — RMSE `967.06`, MAE `687.35` (`0/8` folds won). |
| **`Holt-Winters Additive (Damped & No Trend, s=7)`** | Non-Box-Jenkins exponential smoothing benchmark that weights recent levels and weekly cycles exponentially. | Strong runner-up — RMSE `741.13` (damped) / `741.64` (no trend), confirming smoothing consistently beats lag-7 copying. |
| **`SARIMA(1,1,1)(0,1,1,7)`** | Tests whether adding an `AR(1)` term captures short-lag multi-day weather persistence remaining in `(0,1,1)`. | White-noise residuals (Ljung-Box `p = 0.80` at lag 14); **#1 on intact pre-outage check** (RMSE `663.56`), higher variance on primary window (`795.29`). |
| **`4-Week Same-Weekday Mean`** | Simple multi-week averaging baseline to dampen single-day holiday/weather anomalies without fitting parametric models. | RMSE `902.22` (−6.7% vs. Seasonal Naive); confirms parametric smoothing adds clear value. |
| **`Hourly Seasonal Naive (Lag 168)`** *(Stretch)* | Tested alongside 4W Mean, EWMA Profile, and `Holt-Winters (s=168)` because standard `SARIMAX` at `s=168` is heavy and prone to overfitting. | **Selected (Hourly)** — RMSE **`69.26`**, MAE **`38.74`**; simpler baseline beat `Holt-Winters (s=168)` (`105.21`), which overfit overnight variance. |
| **Chronological Rolling-Origin Validation (8 folds)** | Prevents future data leakage and checks stability across multiple weeks rather than relying on one favorable split. | Confirmed `SARIMA(0,1,1)(0,1,1,7)` leads on both pooled (`740.8`) and mean fold RMSE (`665.1 ± 336.4`). |
| **STL + ADF + ACF/PACF + Ljung-Box** | Statistically justifies trend (`0.79`), seasonality (`0.58`), differencing (`d=1, D=1`), seasonal lag (`s=7`), and residual adequacy. | All model orders derived from evidence, not guesswork. |
| **Causal Same-Weekday Median Imputation** | Fills the 7 sensor-outage days (`2023-04-18`; `2026-11-13`–`18`) strictly using past lag-7/14/21/28 values *inside training only*. | Zero leakage; outage days are **excluded** from EDA totals and validation scoring. |
| **Univariate `Total` Only (No East/West)** | Matches task rule *and* protects forecasts from the abrupt `2025-07-01` West↔East sidewalk split reversal (`31.2% → 74.1%` East at 5 PM). | Guarantees continuous, clean target series with zero arithmetic mismatches. |

## Project Overview

A complete, reproducible Data Science project analyzing hourly and daily bicycle crossings on Seattle's Fremont Bridge (**1 January 2023 – 30 November 2026**) and forecasting daily total crossings for **1–7 December 2026** with strict historical-cutoff leakage prevention.

- **Official Dataset:** Fremont Bridge Combined Bicycle and Scooter Counter (`65db-xm6k`)
- **Provider:** City of Seattle Open Data Portal
- **Official Page:** https://cos-data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counte/65db-xm6k/data_preview
- **Primary CSV Endpoint:** https://cos-data.seattle.gov/api/v3/views/65db-xm6k/export.csv?accessType=DOWNLOAD
- **Alternative CSV Endpoint:** https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD
- **Raw Data Size & Provenance:** `data/raw/fremont_bridge_bicycle_counter_raw.csv` (**124,139 rows × 4 columns, 4.96 MB**), preserved unmodified with SHA-256 verification in `data/raw/dataset_metadata.json`. Because this is a public City of Seattle Open Data CSV under 5 MB, it is included in the repository for out-of-the-box reproducibility; running `python src/data_acquisition.py` re-fetches directly from the official endpoint.
- **GitHub Repository:** https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter

### Data, Scope & What Each Count Column Shows

| Scope Item | Value |
|---|---|
| **Full raw dataset span** | `2012-10-02 13:00` – `2026-11-30 23:00` (**124,139** hourly rows, 1 row/hour, Seattle local time `America/Los_Angeles`) |
| **Excluded pre-2023 history** | **89,819** rows (before `2023-01-01`; retained untouched in `data/raw/` only) |
| **Analysis window (in scope)** | **`2023-01-01 00:00` – `2026-11-30 23:00`** (**34,320** hourly rows; **1,430** calendar days) |
| **Rows after cutoff (`> 2026-11-30`)** | **0** (hard cutoff enforced in code to prevent future data leakage) |
| **Forecast target (Task 2)** | **`2026-12-01` – `2026-12-07`** (7 daily totals, univariate **`Total` only**; optional 168-hour stretch) |

| Actual CSV Column Name | What the Count Shows |
|---|---|
| `Date` | Date and hour of the reading (Seattle local clock time, 1 row per hour). |
| `Fremont Bridge Sidewalks, south of N 34th St Total` | **Combined bicycle (and scooter) crossings on both sidewalks** during that hour (`Total = West + East`; 0 mismatches). *Four pre-2023 values ≥ 1,000 contain commas (`1,004`–`1,097`), parsed via `thousands=","`.* |
| `Fremont Bridge Sidewalks, south of N 34th St Cyclist West Sidewalk` | Crossings counted on the **west sidewalk** during that hour (excluded from forecasting). |
| `Fremont Bridge Sidewalks, south of N 34th St Cyclist East Sidewalk` | Crossings counted on the **east sidewalk** during that hour (excluded from forecasting). |

> **Note:** On `2025-07-01 00:00`, the East and West sidewalk shares abruptly swapped (`31.2% → 74.1%` East at 5:00 PM). The combined `Total` column remained continuous, so forecasting `Total` alone insulates predictions from this directional shift.

## Repository Structure

```
.
├── .gitignore
├── insights_report.pdf                 # Front-page copy: Task 1 Insights Report (2 pages)
├── technical_forecasting_report.pdf    # Front-page copy: Task 2 Technical Report (2 pages)
├── index.html                          # Local interactive project viewer
├── requirements.txt
├── run_all.py                          # Single-command end-to-end pipeline runner
├── README.md
├── data/
│   ├── raw/                            # Unmodified official CSV + dataset_metadata.json
│   └── processed/                      # Cleaned hourly CSV + daily aggregated CSV
├── src/
│   ├── config.py                       # Centralized paths, URLs, cutoffs, seeds & palette
│   ├── data_acquisition.py             # Official download, HTTP & CSV validation (--verify-only)
│   ├── data_cleaning.py                # DST audit, outage detection & daily aggregation
│   ├── data_quality_report.py          # Standalone auditable data-quality CSV & MD
│   ├── exploratory_analysis.py         # Descriptive stats, yearly/monthly/weekday/hourly EDA
│   ├── evaluation.py                   # MAE, RMSE, MAPE, sMAPE, WAPE, bias helpers
│   ├── forecasting.py                  # Daily diagnostics, rolling validation & 7-day forecast
│   ├── forecasting_diagnostics.py      # Cross-fold variability, horizon errors & residuals
│   ├── optional_hourly_forecasting.py  # Optional 168-hour weekly seasonality stretch
│   ├── generate_reports.py             # 2-page ReportLab PDF generators
│   ├── build_notebooks.py              # Generates & executes all 4 Jupyter notebooks
│   ├── build_local_site.py             # Generates index.html local dashboard
│   └── verify_project.py               # Independent automated QA checklist
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_daily_forecasting.ipynb
│   └── 04_hourly_forecasting.ipynb
├── outputs/
│   ├── charts/                         # 19 high-resolution PNG figures
│   ├── tables/                         # Data-quality, EDA, validation, residual & QA tables
│   ├── forecasts/                      # daily_forecast.csv + hourly_forecast_dec2026.csv
│   └── reports/                        # insights_report.pdf + technical_forecasting_report.pdf
└── reports/                            # Mirror copies of both 2-page PDF reports
```

## Quickstart & Reproducibility

**Prerequisites:** Python **3.10+** *(tested on Python 3.13.2)* and `git`. Internet access is optional because the unmodified official raw CSV (`data/raw/fremont_bridge_bicycle_counter_raw.csv`, 4.96 MB) is already included.

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter.git
cd Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Full End-to-End Pipeline
All paths, dates, strict cutoff (`2026-11-30`), and `RANDOM_SEED = 42` are centralized in `src/config.py`.
```bash
python run_all.py

# Useful optional flags (can be combined):
python run_all.py --skip-download      # Reuse included/verified local raw CSV (works offline)
python run_all.py --skip-notebooks     # Skip re-executing Jupyter notebooks
python run_all.py --skip-optional      # Run mandatory tasks only (skip 168-hour stretch)
```

### 4. Step-by-Step Execution (Optional)
Run individual stages in order if inspecting or modifying one step:
1. `python src/data_acquisition.py` — download & validate raw official CSV *(flags: `--verify-only` to validate local copy without downloading; `--local-fallback <path>` to import an unmodified manual CSV export)*
2. `python src/data_cleaning.py` — inspect, apply DST/outage rules, clean hourly data & aggregate daily
3. `python src/data_quality_report.py` — generate `outputs/tables/data_quality_report.{csv,md}`
4. `python src/exploratory_analysis.py` — compute EDA tables & save charts `01`–`11`
5. `python src/forecasting.py` — run diagnostics, 8-fold rolling validation, final 7-day forecast & charts `12`–`16`
6. `python src/forecasting_diagnostics.py` — cross-fold variability, horizon errors, residual checks & charts `18`–`19`
7. `python src/optional_hourly_forecasting.py` — optional 168-hour forecast & chart `17`
8. `python src/generate_reports.py` — regenerate both 2-page PDFs in `outputs/reports/` and `reports/` *(copy to repo root if updating front-page PDFs)*
9. `python src/build_notebooks.py` — rebuild & execute all four Jupyter notebooks top-to-bottom
10. `python src/verify_project.py` — run 14 independent QA assertions & update `outputs/tables/qa_checklist.md`

### 5. Browse Notebooks or Local Interactive Site
```bash
# Option A: Open executed Jupyter notebooks
jupyter notebook notebooks/

# Option B: Build & launch the local interactive viewer (side-by-side PDFs, 19 charts, tables & raw CSV preview)
python src/build_local_site.py
python -m http.server 8080
# Open http://localhost:8080/ in your browser
```

> **Manual Data Download Fallback:** If automated download is blocked by a firewall/proxy, download the CSV directly from the [official Seattle Open Data page](https://cos-data.seattle.gov/Transportation/Fremont-Bridge-Combined-Bicycle-and-Scooter-Counte/65db-xm6k/data_preview) (or `rows.csv?accessType=DOWNLOAD`), save it unmodified to `data/raw/fremont_bridge_bicycle_counter_raw.csv`, and verify with `python src/data_acquisition.py --verify-only`.

## Key Results Summary

### Data Quality, Missing Data, Method & Working (`2023-01-01` to `2026-11-30`)
- **Integrity checks:** **34,320 hourly rows** (**1,430 calendar days**); **0** duplicate rows, **0** duplicate timestamps, **0** missing hourly slots, **0** negative counts, and **0** `Total != West + East` mismatches.
- **Complete daily observations:** **1,423 / 1,430 days (99.51%)**. Raw columns (`Total_raw`, `West_raw`, `East_raw`) are preserved side-by-side in `data/processed/` — no observations are silently deleted.

| Data Issue / Category | Rows | Exact Dates / Hours | Method Used | How It Works & Why |
|---|---:|---|---|---|
| **Spring Forward DST (`02:00 AM`)** | 4 (`NaN`) | Mar 12 ’23; Mar 10 ’24; Mar 9 ’25; Mar 8 ’26 | Keep as `NaN`; mark day complete (**23/23 hrs**) | `02:00 AM` does not exist locally in Seattle; imputing would invent traffic. |
| **Fall Back DST (`01:00 AM`)** | 4 (valid) | Nov 5 ’23; Nov 3 ’24; Nov 2 ’25; Nov 1 ’26 | Flag and keep intact | Counter combines both repeated `01:00 AM` hours into one row (e.g., `120` on Nov 1 ’26 vs. `19`–`35` on adjacent Sundays). |
| **Sensor Outage (`NaN`)** | 11 (`NaN`) | `2023-04-18` (`00:00`–`10:00 AM`) | Set daily `Total = NaN` (incomplete) | Misses morning commute peak; partial sum (`1,215`) would undercount a normal Tuesday. |
| **Sensor Outage (Logged as `0`)** | 133 (`0`) | `2026-11-13 00:00` – `2026-11-18 12:00` | Reclassify to `NaN`; set daily `Total = NaN` | Contains **76 daytime zeros** vs. **0** daytime zeros (`06:00`–`22:00`) anywhere else in 2023–2026 — clearly an outage masked as zero. |
| **Genuine Overnight Zeros** | 352 (`0`) | Strictly `23:00`–`05:00` | Preserve unchanged as `0` | Real low late-night activity, not missing sensor data. |

- **How missing days work in modeling vs. evaluation:**
  - **EDA & validation scoring:** The **7 outage days** stay `NaN` and are **excluded** from daily averages and error metrics so partial/dead days never distort summaries or scores.
  - **Model training only (zero leakage):** Because Holt-Winters and SARIMA need a continuous daily grid (`freq="D"`), missing days inside each training fold (ending at origin `t`) are filled **strictly causally** with the **median of the preceding 4 same-weekday observations** (`t−7, t−14, t−21, t−28` — never using future dates).
  - Full audit log: `outputs/tables/data_quality_report.md` and `outputs/tables/flagged_hourly_records.csv`.

### Exploratory Data Analysis
- **Total crossings (complete days):** **4,045,883** (mean **2,843.2/day**, median **2,727**, SD **1,309.3**, IQR **1,946**).
- **Equivalent Jan–Nov multi-year growth:** **2,589.8/day** (2023) → **2,656.7** (+2.6%, 2024) → **2,938.6** (+10.6%, 2025) → **3,600.8** (+22.5%, 2026; **+39.0%** vs. 2023).
- **Seasonality:** July peak (**4,062.1/day**) vs. December trough (**1,407.9/day**) — **2.89×** swing.
- **Commuting pattern:** Weekdays average **3,160.3/day** vs. weekends **2,051.7/day** (**1.54×**, *p* < 10⁻⁵⁶); bimodal weekday peaks at **08:00 (370.6/hr)** and **17:00 (420.8/hr)** vs. unimodal weekend peak at **14:00 (190.2/hr)**.
- **Sidewalk structural break:** At `2025-07-01 00:00`, East sidewalk share at 5:00 PM abruptly jumped from **31.2%** to **74.1%** (mirroring West). Forecasting `Total` exclusively insulates models from this shift.

### Daily Time Series Forecasting (Cutoff: 30 Nov 2026; Univariate `Total` Only)
- **Primary 8-fold chronological rolling-origin validation** (Oct 6 – Nov 30, 2026; 50 complete days scored):
  - **Selected Model:** `SARIMA(0,1,1)(0,1,1,7)` — MAE **524.56**, RMSE **740.78**, MAPE **28.64%**, WAPE **17.21%** (**−23.4% RMSE vs. Seasonal Naive**).
  - **Mandatory Baseline:** `Seasonal Naive (Lag 7)` — MAE **687.35**, RMSE **967.06**, MAPE **34.23%**, WAPE **22.56%**.
- **Robustness check (8 intact pre-outage weeks ending Nov 12, 2026; 56/56 days):** `SARIMA(1,1,1)(0,1,1,7)` ranked first (RMSE **663.56**), followed closely by `SARIMA(0,1,1)(0,1,1,7)` (**685.88**) and Holt-Winters (**688.67**), all well ahead of Seasonal Naive (**894.51**).
- **Final 7-day forecast (Dec 1–7, 2026):** **12,601** total crossings (`outputs/forecasts/daily_forecast.csv`), avoiding the Thanksgiving (`765`) and Black Friday (`1,047`) lag-7 holiday distortion present in Seasonal Naive (`10,772`).
- **Optional hourly stretch (`s = 168`):** `Hourly Seasonal Naive (Lag 168)` achieved lowest RMSE (**69.26** crossings/hr, MAE **38.74**) across 4 rolling weekly windows (539 scored hours), saved in `outputs/forecasts/hourly_forecast_dec2026.csv`. See `notebooks/04_hourly_forecasting.ipynb` for a dedicated *"What Changed vs. Daily Forecasting?"* comparison table.

## Key Deliverables

- **Task 1 Report (2 pages):** `insights_report.pdf` *(also in `reports/` and `outputs/reports/`)*
- **Task 2 Report (2 pages):** `technical_forecasting_report.pdf` *(also in `reports/` and `outputs/reports/`)*
- **Forecast CSVs:** `outputs/forecasts/daily_forecast.csv`, `outputs/forecasts/hourly_forecast_dec2026.csv`
- **Data-Quality & QA:** `outputs/tables/data_quality_report.md`, `outputs/tables/qa_checklist.md`
- **Executed Notebooks:** `notebooks/01_data_inspection.ipynb` – `04_hourly_forecasting.ipynb`
- **Charts (19 PNGs):** `outputs/charts/`

## How These Data Science Skills Apply to SaaS Products

> **Note:** The insights and forecasts in this repository are based **exclusively** on the public City of Seattle Fremont Bridge dataset, which contains **no proprietary SaaS or customer data**. The points below illustrate **potential applications** of the exact methodologies demonstrated here to SaaS knowledge-base analytics products (such as **Document360**, which tracks article views and reads, reader behaviour, search queries, zero-result searches, article feedback, and Eddy AI search interactions).

- **A. Time Series Forecasting:** The same seasonal differencing, weekly lag benchmarking (`t − 7`), rolling-origin validation, and prediction-interval workflow used here to forecast bridge crossings could be applied to predict future search demand, article views, and Eddy AI search interaction volume—helping product and infrastructure teams plan capacity and detect unexpected demand shifts early.
- **B. Exploratory Data Analysis (EDA):** Decomposing activity by weekday vs. weekend, hour of day, and month-over-month equivalent periods translates directly to analysing reader engagement patterns, peak documentation usage windows, and long-term adoption changes across article reads, search queries, and feedback scores.
- **C. Missing-Data Analysis:** Distinguishing genuine zeros (e.g., quiet overnight hours) from logging outages (e.g., 133 consecutive zero-logged hours) and timezone/DST effects is directly analogous to auditing incomplete analytics telemetry or tracking gaps before drawing conclusions from zero-result search rates or feedback counts.
- **D. Anomaly Detection:** Separating real peak/holiday shifts (summer weekdays, Thanksgiving) from instrumentation breaks (abrupt `2025-07-01` West/East sidewalk reversal) mirrors monitoring SaaS metrics for sudden spikes in zero-result searches, broken tracking events, or unusual shifts in Eddy AI query volume.
- **E. Model Evaluation:** Enforcing strict chronological cutoffs, comparing complex models against simple seasonal baselines across multiple rolling windows (rather than a single favourable period), and verifying residual diagnostics reflect the exact governance required before deploying predictive features into a production analytics platform.
