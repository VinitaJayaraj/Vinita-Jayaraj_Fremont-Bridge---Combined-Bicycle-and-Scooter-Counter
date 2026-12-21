"""Optional stretch task: Hourly bicycle crossing forecasting (168-hour horizon).

Forecasts 2026-12-01 00:00 through 2026-12-07 23:00 (168 consecutive hours)
using only cleaned hourly Total observations through 2026-11-30 23:00.
Compares:
  1. Hourly Seasonal Naive (lag = 168 hours, same hour last week)
  2. 4-Week Same-Weekday-Hour Mean (lags 168, 336, 504, 672)
  3. Exponentially Weighted Same-Weekday-Hour Profile (EWMA, alpha=0.35 over last 8 weeks)
  4. Holt-Winters Additive (seasonal_periods=168 on trailing 10 weeks)

Evaluates chronologically across 4 rolling 168-hour windows, excluding confirmed
sensor outage hours from error metrics.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from evaluation import compute_all_metrics

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FORECASTS_DIR = PROJECT_ROOT / "outputs" / "forecasts"

CUTOFF_TS = pd.Timestamp("2026-11-30 23:00:00")
FC_START = pd.Timestamp("2026-12-01 00:00:00")
FC_END = pd.Timestamp("2026-12-07 23:00:00")
SEASON_H = 168
HORIZON_H = 168

PRIMARY = "#1B4F72"
ACCENT = "#D35400"
TEAL = "#148F77"
MUTED = "#7F8C8D"


def causal_hourly_impute(s_raw: pd.Series, max_weeks: int = 4) -> pd.Series:
    """Impute NaN hourly values strictly causally using same-hour-last-k-weeks median."""
    s = s_raw.copy().astype(float)
    na_positions = np.where(s.isna())[0]
    for pos in na_positions:
        vals = []
        for k in range(1, max_weeks + 1):
            lp = pos - SEASON_H * k
            if lp >= 0 and pd.notna(s_raw.iloc[lp]):
                vals.append(float(s_raw.iloc[lp]))
        if not vals:
            prev = s.iloc[:pos].dropna()
            vals = prev.tail(24).tolist()
        if vals:
            s.iloc[pos] = float(np.median(vals))
    return s


def predict_hourly_snaive(train_raw: pd.Series, train_imp: pd.Series) -> np.ndarray:
    preds = np.empty(HORIZON_H, dtype=float)
    n = len(train_raw)
    for h in range(HORIZON_H):
        v = train_raw.iloc[n - SEASON_H + h]
        preds[h] = float(v) if pd.notna(v) else float(train_imp.iloc[n - SEASON_H + h])
    return np.clip(preds, 0.0, None)


def predict_hourly_4w_mean(train_raw: pd.Series, train_imp: pd.Series, weeks: int = 4) -> np.ndarray:
    preds = np.empty(HORIZON_H, dtype=float)
    n = len(train_raw)
    for h in range(HORIZON_H):
        vals = []
        for k in range(1, weeks + 1):
            pos = n - SEASON_H * k + h
            if pos >= 0:
                v = train_raw.iloc[pos]
                vals.append(float(v) if pd.notna(v) else float(train_imp.iloc[pos]))
        preds[h] = float(np.mean(vals))
    return np.clip(preds, 0.0, None)


def predict_hourly_ewma_profile(
    train_raw: pd.Series, train_imp: pd.Series, weeks: int = 8, decay: float = 0.65
) -> np.ndarray:
    """Recency-weighted average of the same weekday-hour across trailing weeks."""
    preds = np.empty(HORIZON_H, dtype=float)
    n = len(train_raw)
    for h in range(HORIZON_H):
        vals, weights = [], []
        for k in range(1, weeks + 1):
            pos = n - SEASON_H * k + h
            if pos >= 0:
                v = train_raw.iloc[pos]
                vals.append(float(v) if pd.notna(v) else float(train_imp.iloc[pos]))
                weights.append(decay ** (k - 1))
        preds[h] = float(np.average(vals, weights=weights))
    return np.clip(preds, 0.0, None)


def predict_hourly_hw(train_imp: pd.Series, trail_weeks: int = 10) -> np.ndarray:
    """Additive Holt-Winters with weekly hourly seasonality (s=168) on recent window."""
    sub = train_imp.tail(SEASON_H * trail_weeks).astype(float)
    model = ExponentialSmoothing(
        sub,
        trend=None,
        seasonal="add",
        seasonal_periods=SEASON_H,
        initialization_method="heuristic",
    )
    fit = model.fit(optimized=True)
    return np.clip(fit.forecast(HORIZON_H).values.astype(float), 0.0, None)


def run_hourly_forecasting(save_outputs: bool = True) -> Dict[str, object]:
    sns.set_theme(style="whitegrid", context="notebook")
    hourly = pd.read_csv(
        PROCESSED_DIR / "fremont_hourly_cleaned_2023_2026.csv",
        index_col="Date_dt",
        parse_dates=True,
    )
    # Hard cutoff
    hourly = hourly.loc[:CUTOFF_TS].copy()
    s_raw = hourly["Total"].copy()  # NaNs for DST nonexistent + outage hours

    models = [
        "Hourly Seasonal Naive (Lag 168)",
        "4-Week Same-Hour Mean",
        "EWMA Same-Hour Profile (8W)",
        "Holt-Winters Additive (s=168)",
    ]

    # Chronological rolling-origin validation: 4 weekly 168-hour windows ending 2026-11-30
    n_folds = 4
    records = []
    for fold_idx in range(n_folds, 0, -1):
        val_end = CUTOFF_TS - pd.Timedelta(hours=(fold_idx - 1) * HORIZON_H)
        val_start = val_end - pd.Timedelta(hours=HORIZON_H - 1)
        origin = val_start - pd.Timedelta(hours=1)

        tr_raw = s_raw.loc[:origin].copy()
        tr_imp = causal_hourly_impute(tr_raw, max_weeks=4)
        val_ts = pd.date_range(val_start, val_end, freq="h")
        actuals = s_raw.reindex(val_ts).values.astype(float)

        fold_num = n_folds - fold_idx + 1
        preds_map = {
            "Hourly Seasonal Naive (Lag 168)": predict_hourly_snaive(tr_raw, tr_imp),
            "4-Week Same-Hour Mean": predict_hourly_4w_mean(tr_raw, tr_imp),
            "EWMA Same-Hour Profile (8W)": predict_hourly_ewma_profile(tr_raw, tr_imp),
            "Holt-Winters Additive (s=168)": predict_hourly_hw(tr_imp, trail_weeks=10),
        }
        for m_name, p in preds_map.items():
            for h_i, ts in enumerate(val_ts):
                records.append(
                    {
                        "Fold": fold_num,
                        "Timestamp": ts,
                        "Model": m_name,
                        "Actual": actuals[h_i],
                        "Predicted": p[h_i],
                    }
                )

    val_df = pd.DataFrame(records)
    comp_rows = []
    for m_name, grp in val_df.groupby("Model", sort=False):
        eg = grp[grp["Actual"].notna()]
        m = compute_all_metrics(eg["Actual"].values, eg["Predicted"].values, min_actual_mape=1.0)
        comp_rows.append(
            {
                "Model": m_name,
                "N_Folds": int(eg["Fold"].nunique()),
                "N_Hours_Scored": m["n_eval"],
                "MAE": round(m["MAE"], 2),
                "RMSE": round(m["RMSE"], 2),
                "MAPE_gt1": round(m["MAPE"], 2),
                "sMAPE": round(m["sMAPE"], 2),
                "WAPE": round(m["WAPE"], 2),
            }
        )
    comp_df = pd.DataFrame(comp_rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
    selected_model = str(comp_df.iloc[0]["Model"])

    # Final 168-hour forecast
    full_imp = causal_hourly_impute(s_raw, max_weeks=4)
    final_map = {
        "Hourly Seasonal Naive (Lag 168)": predict_hourly_snaive(s_raw, full_imp),
        "4-Week Same-Hour Mean": predict_hourly_4w_mean(s_raw, full_imp),
        "EWMA Same-Hour Profile (8W)": predict_hourly_ewma_profile(s_raw, full_imp),
        "Holt-Winters Additive (s=168)": predict_hourly_hw(full_imp, trail_weeks=10),
    }
    fc_ts = pd.date_range(FC_START, FC_END, freq="h")
    assert len(fc_ts) == 168
    sel_pred = final_map[selected_model]
    sn_pred = final_map["Hourly Seasonal Naive (Lag 168)"]

    fc_df = pd.DataFrame(
        {
            "Forecast_Timestamp": [str(t) for t in fc_ts],
            "Day_of_Week": [t.day_name() for t in fc_ts],
            "Hour": [int(t.hour) for t in fc_ts],
            "Selected_Model": selected_model,
            "Predicted_Total": np.rint(sel_pred).astype(int),
            "Predicted_Total_Float": np.round(sel_pred, 2),
            "Hourly_Seasonal_Naive": np.rint(sn_pred).astype(int),
        }
    )

    if save_outputs:
        FORECASTS_DIR.mkdir(parents=True, exist_ok=True)
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        CHARTS_DIR.mkdir(parents=True, exist_ok=True)

        fc_df.to_csv(FORECASTS_DIR / "hourly_forecast_dec2026.csv", index=False)
        comp_df.to_csv(TABLES_DIR / "hourly_model_comparison.csv", index=False)

        # Chart 17: Hourly Forecast Dec 1-7, 2026 vs Trailing Week
        fig, ax = plt.subplots(figsize=(12.6, 4.6))
        recent = s_raw.loc["2026-11-24 00:00:00":"2026-11-30 23:00:00"]
        ax.plot(recent.index, recent.values, color=PRIMARY, linewidth=1.2, alpha=0.85, label="Actual (Nov 24–30, 2026)")
        ax.axvline(pd.Timestamp("2026-11-30 23:30:00"), color="#333", linestyle=":", linewidth=1.4, label="Cutoff: 30 Nov 2026 23:00")
        ax.plot(fc_ts, sel_pred, color=ACCENT, linewidth=1.5, label=f"Selected: {selected_model}")
        if selected_model != "Hourly Seasonal Naive (Lag 168)":
            ax.plot(fc_ts, sn_pred, color=TEAL, linewidth=1.0, linestyle="--", alpha=0.78, label="Hourly Seasonal Naive (Lag 168)")
        ax.set_title("Optional Stretch: 168-Hour Bicycle Crossing Forecast (Dec 1–7, 2026)")
        ax.set_xlabel("Timestamp (Seattle Local Time)")
        ax.set_ylabel("Crossings per Hour")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        plt.xticks(rotation=30, ha="right")
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "17_hourly_forecast_dec2026.png", dpi=220)
        plt.close(fig)

    summary = {
        "cutoff_timestamp": str(CUTOFF_TS),
        "forecast_horizon_hours": 168,
        "selected_model": selected_model,
        "comparison": comp_df.to_dict(orient="records"),
        "daily_sum_implied_by_hourly_forecast": (
            fc_df.assign(Date=pd.to_datetime(fc_df["Forecast_Timestamp"]).dt.date)
            .groupby("Date")["Predicted_Total"]
            .sum()
            .astype(int)
            .to_dict()
        ),
    }
    summary["daily_sum_implied_by_hourly_forecast"] = {
        str(k): int(v) for k, v in summary["daily_sum_implied_by_hourly_forecast"].items()
    }
    with open(TABLES_DIR / "hourly_forecasting_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_hourly_forecasting(save_outputs=True)
    print("Hourly Model Comparison:")
    print(pd.DataFrame(res["comparison"]).to_string(index=False))
    print("\nSelected hourly model:", res["selected_model"])
    print("Implied daily totals:", res["daily_sum_implied_by_hourly_forecast"])
