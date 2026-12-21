"""Generate and execute all four reproducible Jupyter notebooks.

Notebooks created in notebooks/:
  - 01_data_inspection.ipynb
  - 02_exploratory_data_analysis.ipynb
  - 03_daily_forecasting.ipynb
  - 04_hourly_forecasting.ipynb

Uses nbformat + nbclient to execute every cell top-to-bottom and persist real outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import nbformat
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_DIR = PROJECT_ROOT / "notebooks"


def make_nb(cells_spec: List[Tuple[str, str]]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.13"}
    for kind, src in cells_spec:
        if kind == "md":
            nb.cells.append(nbformat.v4.new_markdown_cell(src))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(src))
    return nb


def build_nb01() -> nbformat.NotebookNode:
    return make_nb([
        ("md", "# 01 — Data Inspection, Validation, DST Handling & Missing-Value Treatment\n\n"
               "**Dataset:** Fremont Bridge Combined Bicycle and Scooter Counter (`65db-xm6k`), City of Seattle Open Data Portal.\n\n"
               "**Historical Analysis Period:** `2023-01-01 00:00:00` to `2026-11-30 23:00:00` (inclusive)."),
        ("code", "import json, sys\nfrom pathlib import Path\nimport pandas as pd\nimport numpy as np\n\n"
                 "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                 "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
                 "from data_cleaning import load_raw_dataset, inspect_full_dataset, clean_hourly_dataset, aggregate_daily, run_cleaning_pipeline\n\n"
                 "meta_path = PROJECT_ROOT / 'data' / 'raw' / 'dataset_metadata.json'\n"
                 "with open(meta_path, 'r', encoding='utf-8') as f:\n"
                 "    metadata = json.load(f)\n"
                 "print('Source URL:', metadata['source_url_used'])\n"
                 "print('SHA-256:', metadata['validation']['sha256'])\n"
                 "print('Raw size:', f\"{metadata['validation']['file_size_bytes']:,} bytes\")"),
        ("md", "## 1. Inspect Full Unmodified Raw Dataset"),
        ("code", "df_raw = load_raw_dataset()\n"
                 "full_info = inspect_full_dataset(df_raw)\n"
                 "print('Shape:', df_raw.shape)\n"
                 "print('Actual columns:')\n"
                 "for c in df_raw.columns:\n"
                 "    print(' -', c)\n"
                 "print('\\nDtypes (parsed with thousands=\",\"):')\n"
                 "print(df_raw.dtypes)\n"
                 "print('\\nFirst 5 rows:')\n"
                 "display(df_raw.head())\n"
                 "print('Last 5 rows:')\n"
                 "display(df_raw.tail())\n"
                 "print('\\nFull dataset summary:')\n"
                 "print(json.dumps(full_info, indent=2))"),
        ("md", "## 2. Analysis Window Filtering, DST Transitions & Outage Classification\n\n"
               "Key checks performed:\n"
               "- Seattle local timestamps (`America/Los_Angeles`), no blind UTC conversion.\n"
               "- Spring Forward DST Sundays (`02:00 AM` non-existent hour) retained as valid 23-hour complete days.\n"
               "- Fall Back DST Sundays (`01:00 AM` combined row) flagged and preserved intact.\n"
               "- `2023-04-18` (11-hour `NaN` outage) and `2026-11-13 00:00` to `2026-11-18 12:00` (133 consecutive zero-logged outage hours) flagged and excluded from complete daily totals.\n"
               "- All **352** genuine overnight zero-count hours (`23:00–05:00`) preserved."),
        ("code", "df_hourly, quality_summary = clean_hourly_dataset(df_raw)\n"
                 "df_daily, agg_summary = aggregate_daily(df_hourly)\n\n"
                 "print('Flag distribution (2023-01-01 to 2026-11-30):')\n"
                 "print(df_hourly['data_quality_flag'].value_counts())\n"
                 "print('\\nComplete vs. incomplete days:')\n"
                 "print(f\"Complete: {agg_summary['complete_days']} / {agg_summary['total_calendar_days']} ({agg_summary['complete_days_pct']:.2f}%)\")\n"
                 "display(pd.DataFrame(agg_summary['incomplete_day_details']))"),
        ("md", "## 3. Before vs. After Quality Summary & Flagged Outage Inspection"),
        ("code", "print('Before cleaning:', json.dumps(quality_summary['before_cleaning'], indent=2))\n"
                 "print('After cleaning:', json.dumps(quality_summary['after_cleaning'], indent=2))\n"
                 "print('Sidewalk direction shift check:', json.dumps(quality_summary['sidewalk_direction_shift'], indent=2))\n"
                 "print('\\nSample Spring Forward DST rows:')\n"
                 "display(df_hourly[df_hourly['data_quality_flag'] == 'dst_spring_forward_nonexistent'][['Date','Total_raw','Total','data_quality_flag']])\n"
                 "print('Sample Fall Back DST rows:')\n"
                 "display(df_hourly[df_hourly['data_quality_flag'] == 'dst_fall_back_combined_hour'][['Date','Total_raw','Total','data_quality_flag']])\n"
                 "summary_tbl = pd.read_csv(PROJECT_ROOT / 'outputs' / 'tables' / 'data_quality_summary.csv')\n"
                 "display(summary_tbl)"),
    ])


def build_nb02() -> nbformat.NotebookNode:
    return make_nb([
        ("md", "# 02 — Exploratory Data Analysis (EDA)\n\n"
               "Comprehensive analysis of cleaned Fremont Bridge bicycle crossings from **1 Jan 2023 to 30 Nov 2026**.\n"
               "All statistics are computed directly from the cleaned processed datasets (`1,423` complete days; `34,172` valid hourly observations)."),
        ("code", "import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
                 "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                 "TABLES = PROJECT_ROOT / 'outputs' / 'tables'\n"
                 "CHARTS = PROJECT_ROOT / 'outputs' / 'charts'\n\n"
                 "with open(TABLES / 'eda_summary.json', 'r', encoding='utf-8') as f:\n"
                 "    eda = json.load(f)\n"
                 "print('Total crossings (all valid hours):', f\"{eda['total_crossings_all_valid_hours']:,}\")\n"
                 "print('Total crossings (complete days):  ', f\"{eda['total_crossings_complete_days']:,}\")"),
        ("md", "## 1. Descriptive Statistics"),
        ("code", "desc_df = pd.read_csv(TABLES / 'descriptive_statistics.csv')\n"
                 "display(desc_df)"),
        ("md", "## 2. Yearly & Equivalent-Period (Jan–Nov) Growth Analysis"),
        ("code", "yearly_df = pd.read_csv(TABLES / 'yearly_summary.csv')\n"
                 "display(yearly_df)\n"
                 "display(Image(filename=str(CHARTS / '11_yearly_equivalent_jannov.png')))"),
        ("md", "## 3. Monthly Seasonality & Daily Time-Series Trend"),
        ("code", "monthly_df = pd.read_csv(TABLES / 'monthly_summary.csv')\n"
                 "display(monthly_df)\n"
                 "display(Image(filename=str(CHARTS / '01_daily_trend.png')))\n"
                 "display(Image(filename=str(CHARTS / '02_rolling_7day_yearly_overlay.png')))\n"
                 "display(Image(filename=str(CHARTS / '03_monthly_activity.png')))"),
        ("md", "## 4. Weekday vs. Weekend & Hourly Commuting Patterns"),
        ("code", "weekday_df = pd.read_csv(TABLES / 'weekday_summary.csv')\n"
                 "display(weekday_df)\n"
                 "print('Weekday vs. Weekend Statistical Tests:')\n"
                 "print(json.dumps(eda['weekday_vs_weekend'], indent=2))\n"
                 "print('Peak hours:', json.dumps(eda['hourly_peaks'], indent=2))\n"
                 "display(Image(filename=str(CHARTS / '04_weekday_activity.png')))\n"
                 "display(Image(filename=str(CHARTS / '05_hourly_pattern.png')))\n"
                 "display(Image(filename=str(CHARTS / '06_weekday_vs_weekend_hourly.png')))\n"
                 "display(Image(filename=str(CHARTS / '07_heatmaps_hour_month.png')))"),
        ("md", "## 5. Distributions, Outliers & Structural Sidewalk Direction Break"),
        ("code", "print('Daily outliers summary:', json.dumps(eda['daily_outliers'], indent=2))\n"
                 "print('Hourly outliers summary (top 5 high):', json.dumps(eda['hourly_outliers']['top_5_high'], indent=2))\n"
                 "display(Image(filename=str(CHARTS / '08_distributions.png')))\n"
                 "display(Image(filename=str(CHARTS / '09_outlier_analysis.png')))\n"
                 "display(Image(filename=str(CHARTS / '10_sidewalk_direction_shift.png')))"),
    ])


def build_nb03() -> nbformat.NotebookNode:
    return make_nb([
        ("md", "# 03 — Daily Time Series Forecasting (1–7 December 2026)\n\n"
               "- **Target Variable:** Daily `Total` crossings only (East & West columns strictly excluded).\n"
               "- **Historical Cutoff:** `30 November 2026` (zero data leakage).\n"
               "- **Validation:** 8-fold chronological rolling-origin validation (7-day horizon), plus pre-outage 8-fold robustness check."),
        ("code", "import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
                 "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                 "TABLES = PROJECT_ROOT / 'outputs' / 'tables'\n"
                 "CHARTS = PROJECT_ROOT / 'outputs' / 'charts'\n"
                 "FC = PROJECT_ROOT / 'outputs' / 'forecasts'\n\n"
                 "with open(TABLES / 'daily_forecasting_summary.json', 'r', encoding='utf-8') as f:\n"
                 "    fs = json.load(f)\n"
                 "print('Cutoff date:', fs['cutoff_date'])\n"
                 "print('Selected model:', fs['selected_model'])"),
        ("md", "## 1. Stationarity, Autocorrelation & STL Decomposition Diagnostics"),
        ("code", "print(json.dumps(fs['diagnostics'], indent=2))\n"
                 "display(Image(filename=str(CHARTS / '12_ts_diagnostics_acf_pacf.png')))\n"
                 "display(Image(filename=str(CHARTS / '13_ts_decomposition.png')))"),
        ("md", "## 2. Chronological Rolling-Origin Validation Comparison"),
        ("code", "comp_primary = pd.read_csv(TABLES / 'daily_model_comparison.csv')\n"
                 "print('Primary 8-fold evaluation (Oct 6 – Nov 30, 2026; 50 complete days scored):')\n"
                 "display(comp_primary)\n\n"
                 "comp_pre = pd.read_csv(TABLES / 'daily_model_comparison_pre_outage.csv')\n"
                 "print('Robustness check — 8 intact folds ending Nov 12, 2026 (56/56 days):')\n"
                 "display(comp_pre)\n\n"
                 "print('SARIMA Residual & Convergence Diagnostics:')\n"
                 "print(json.dumps(fs['sarima_fit_diagnostics'], indent=2))\n"
                 "display(Image(filename=str(CHARTS / '16_model_comparison_metrics.png')))\n"
                 "display(Image(filename=str(CHARTS / '14_model_validation_folds.png')))"),
        ("md", "## 3. Per-Fold Variability, Residual Diagnostics & Horizon Profile"),
        ("code", "var_df = pd.read_csv(TABLES / 'daily_model_fold_variability.csv')\n"
                 "display(var_df)\n"
                 "display(Image(filename=str(CHARTS / '19_fold_variability_boxplot.png')))\n"
                 "with open(TABLES / 'daily_residual_diagnostics.json', 'r', encoding='utf-8') as f:\n"
                 "    print(json.dumps(json.load(f), indent=2))\n"
                 "display(Image(filename=str(CHARTS / '18_residual_diagnostics.png')))\n"
                 "fold_df = pd.read_csv(TABLES / 'daily_validation_by_fold.csv')\n"
                 "display(fold_df[fold_df['Model'].isin([fs['selected_model'], 'Seasonal Naive (Lag 7)'])].sort_values(['Fold', 'Model']))"),
        ("md", "## 4. Final 7-Day Forecast (1–7 December 2026) & Uncertainty"),
        ("code", "fc_df = pd.read_csv(FC / 'daily_forecast.csv')\n"
                 "display(fc_df)\n"
                 "print('7-day total predicted:', int(fc_df['Predicted_Total'].sum()))\n"
                 "print('7-day total Seasonal Naive:', int(fc_df['Seasonal_Naive_Prediction'].sum()))\n"
                 "assert len(fc_df) == 7 and (fc_df['Predicted_Total'] >= 0).all()\n"
                 "display(Image(filename=str(CHARTS / '15_daily_forecast_dec2026.png')))\n\n"
                 "print('All candidate models final 7-day forecasts:')\n"
                 "all_fc = pd.read_csv(FC / 'daily_forecast_all_models.csv')\n"
                 "display(all_fc.pivot(index=['Forecast_Date','Day_of_Week'], columns='Model', values='Predicted_Rounded'))"),
    ])


def build_nb04() -> nbformat.NotebookNode:
    return make_nb([
        ("md", "# 04 — Optional Stretch: Hourly Time Series Forecasting (168 Hours)\n\n"
               "Forecasts hourly `Total` bicycle crossings for **2026-12-01 00:00 through 2026-12-07 23:00** (`168` consecutive hours) "
               "using weekly hourly seasonality `s = 168`, evaluated chronologically over 4 rolling weekly windows."),
        ("md", "## What Changed vs. Daily Forecasting?\n\n"
               "| Aspect | Daily Forecasting (`03_daily_forecasting.ipynb`) | Hourly Forecasting (This Notebook) | Why It Changed |\n"
               "|---|---|---|---|\n"
               "| **Horizon** | 7 days | **168 hours** (7 × 24) | 24× longer forecast horizon increases variance and complexity |\n"
               "| **Seasonal Period (`s`)** | `s = 7` | **`s = 168`** (hour-of-week) | Must capture both diurnal peaks (08:00/17:00) and weekday/weekend shift |\n"
               "| **Model Family** | Seasonal Naive, 4W Mean, Holt-Winters, SARIMA | Hourly Seasonal Naive, 4W Same-Hour Mean, EWMA Profile, Holt-Winters (`s=168`) | Standard SARIMAX with `s=168` is computationally expensive; profile & lag models are more robust and transparent |\n"
               "| **Validation Folds** | 8 weekly folds (50 complete days) | **4 weekly folds** (539 scored hours) | Balances runtime while preserving strict chronological out-of-sample testing |\n"
               "| **Imputation Rule** | Causal 4-week same-weekday median | **Causal 4-week same-weekday-hour median** | Preserves hour-of-day shape without future leakage |\n"
               "| **MAPE Handling** | Standard `MAPE` (all daily actuals ≥ 105) | **`MAPE_gt1`**, `sMAPE`, and `WAPE` | Prevents division by zero on **352** genuine overnight zero hours and tiny 1–5 counts |\n"
               "| **DST Effects** | Spring Forward = valid 23-hour complete day | Single `02:00 AM` slot is `NaN`; Fall Back `01:00 AM` row spikes (~2×) | Hourly lag-168 alignment is directly sensitive to clock transitions |\n"
               "| **Winning Model** | `SARIMA(0,1,1)(0,1,1,7)` (−23.4% RMSE vs. baseline) | **`Hourly Seasonal Naive (Lag 168)`** (RMSE `69.26`) | Fitting 168 seasonal states in `Holt-Winters (s=168)` overfits overnight noise (RMSE `105.21`), so the simpler lag-168 baseline wins honestly |"),
        ("code", "import json\nfrom pathlib import Path\nimport pandas as pd\nfrom IPython.display import Image, display\n\n"
                 "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
                 "TABLES = PROJECT_ROOT / 'outputs' / 'tables'\n"
                 "CHARTS = PROJECT_ROOT / 'outputs' / 'charts'\n"
                 "FC = PROJECT_ROOT / 'outputs' / 'forecasts'\n\n"
                 "with open(TABLES / 'hourly_forecasting_summary.json', 'r', encoding='utf-8') as f:\n"
                 "    hs = json.load(f)\n"
                 "print('Cutoff timestamp:', hs['cutoff_timestamp'])\n"
                 "print('Selected hourly model:', hs['selected_model'])"),
        ("md", "## 1. Hourly Rolling-Origin Validation Comparison"),
        ("code", "comp_h = pd.read_csv(TABLES / 'hourly_model_comparison.csv')\n"
                 "display(comp_h)"),
        ("md", "## 2. 168-Hour Forecast Preview & Daily Implied Totals"),
        ("code", "h_fc = pd.read_csv(FC / 'hourly_forecast_dec2026.csv')\n"
                 "print('Hourly forecast shape:', h_fc.shape)\n"
                 "display(h_fc.head(12))\n"
                 "display(h_fc.tail(12))\n"
                 "print('\\nImplied daily totals summed from hourly forecast:')\n"
                 "daily_sum = pd.Series(hs['daily_sum_implied_by_hourly_forecast'], name='Implied_Daily_Total')\n"
                 "display(daily_sum.to_frame())\n"
                 "display(Image(filename=str(CHARTS / '17_hourly_forecast_dec2026.png')))"),
    ])


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("01_data_inspection.ipynb", build_nb01),
        ("02_exploratory_data_analysis.ipynb", build_nb02),
        ("03_daily_forecasting.ipynb", build_nb03),
        ("04_hourly_forecasting.ipynb", build_nb04),
    ]
    for filename, builder in specs:
        nb = builder()
        client = NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}})
        client.execute()
        out_path = NB_DIR / filename
        with open(out_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"Executed and saved: {out_path.name} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
