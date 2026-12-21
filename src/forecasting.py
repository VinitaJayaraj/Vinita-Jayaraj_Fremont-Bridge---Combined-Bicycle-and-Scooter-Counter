"""Daily time series diagnostics, modeling, chronological rolling-origin
validation, model selection, and 7-day forecasting module.

Strictly uses only the Total daily crossing series through 2026-11-30.
Zero observations from East/West columns or after 2026-11-30 are ever used.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from data_cleaning import causal_weekday_impute
from evaluation import build_comparison_table, compute_all_metrics

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FORECASTS_DIR = PROJECT_ROOT / "outputs" / "forecasts"

CUTOFF_DATE = pd.Timestamp("2026-11-30")
FORECAST_START = pd.Timestamp("2026-12-01")
FORECAST_END = pd.Timestamp("2026-12-07")
HORIZON = 7
SEASONAL_PERIOD = 7

PRIMARY = "#1B4F72"
SECONDARY = "#2E86C1"
ACCENT = "#D35400"
TEAL = "#148F77"
PURPLE = "#6C3483"
MUTED = "#7F8C8D"


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "font.family": "DejaVu Sans",
        }
    )


def run_time_series_diagnostics(daily_total: pd.Series) -> Dict[str, object]:
    """Run ADF stationarity tests, STL decomposition, ACF/PACF charts, and rolling stats."""
    configure_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # Strictly truncate at cutoff
    s_raw = daily_total.loc[:CUTOFF_DATE].copy()
    s_imp, _ = causal_weekday_impute(s_raw, window_weeks=4)

    # ADF tests: level, first difference, seasonal (lag 7) difference
    adf_level = adfuller(s_imp.dropna(), autolag="AIC")
    adf_diff1 = adfuller(s_imp.diff(1).dropna(), autolag="AIC")
    adf_diff7 = adfuller(s_imp.diff(7).dropna(), autolag="AIC")
    adf_diff1_7 = adfuller(s_imp.diff(7).diff(1).dropna(), autolag="AIC")

    diagnostics = {
        "cutoff_date": str(CUTOFF_DATE.date()),
        "n_calendar_days": int(len(s_raw)),
        "n_complete_days": int(s_raw.notna().sum()),
        "n_imputed_for_ts_tests_only": int(s_raw.isna().sum()),
        "adf_level": {
            "statistic": round(float(adf_level[0]), 4),
            "p_value": float(adf_level[1]),
            "used_lag": int(adf_level[2]),
            "stationary_at_5pct": bool(adf_level[1] < 0.05),
        },
        "adf_diff1": {
            "statistic": round(float(adf_diff1[0]), 4),
            "p_value": float(adf_diff1[1]),
            "used_lag": int(adf_diff1[2]),
            "stationary_at_5pct": bool(adf_diff1[1] < 0.05),
        },
        "adf_seasonal_diff7": {
            "statistic": round(float(adf_diff7[0]), 4),
            "p_value": float(adf_diff7[1]),
            "used_lag": int(adf_diff7[2]),
            "stationary_at_5pct": bool(adf_diff7[1] < 0.05),
        },
        "adf_diff1_and_diff7": {
            "statistic": round(float(adf_diff1_7[0]), 4),
            "p_value": float(adf_diff1_7[1]),
            "used_lag": int(adf_diff1_7[2]),
            "stationary_at_5pct": bool(adf_diff1_7[1] < 0.05),
        },
        "autocorrelations": {
            f"lag_{lag}": round(float(s_imp.autocorr(lag=lag)), 4)
            for lag in [1, 2, 3, 6, 7, 14, 21, 28]
        },
    }

    # Plot 12: Rolling mean/SD + ACF + PACF
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    roll30_mean = s_raw.rolling(30, min_periods=20).mean()
    roll30_std = s_raw.rolling(30, min_periods=20).std()

    axes[0, 0].plot(s_raw.index, s_raw, color=SECONDARY, alpha=0.35, linewidth=0.7, label="Daily Total")
    axes[0, 0].plot(roll30_mean.index, roll30_mean, color=PRIMARY, linewidth=2.0, label="30-day rolling mean")
    axes[0, 0].set_title("Daily Total & 30-Day Rolling Mean")
    axes[0, 0].set_ylabel("Crossings")
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    axes[0, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    axes[0, 1].plot(roll30_std.index, roll30_std, color=ACCENT, linewidth=1.8, label="30-day rolling SD")
    axes[0, 1].set_title("30-Day Rolling Standard Deviation (Volatility)")
    axes[0, 1].set_ylabel("Std. Dev. (Crossings)")
    axes[0, 1].legend(loc="upper left", fontsize=8.5)
    axes[0, 1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[0, 1].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    plot_acf(s_imp, lags=35, ax=axes[1, 0], color=PRIMARY)
    axes[1, 0].set_title("ACF of Daily Total (Strong Spikes at Lags 7, 14, 21, 28)")
    axes[1, 0].set_xlabel("Lag (Days)")

    plot_pacf(s_imp, lags=35, method="ywm", ax=axes[1, 1], color=TEAL)
    axes[1, 1].set_title("PACF of Daily Total")
    axes[1, 1].set_xlabel("Lag (Days)")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "12_ts_diagnostics_acf_pacf.png", dpi=220)
    plt.close(fig)

    # Plot 13: STL Decomposition (period=7)
    stl = STL(s_imp, period=7, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(12, 8.0), sharex=True)
    axes[0].plot(s_imp.index, s_imp, color=PRIMARY, linewidth=0.8)
    axes[0].set_ylabel("Observed")
    axes[0].set_title("STL Decomposition of Daily Bicycle Crossings (Weekly Period = 7)")
    axes[1].plot(stl.trend.index, stl.trend, color=TEAL, linewidth=1.8)
    axes[1].set_ylabel("Trend")
    # Show last 12 weeks or full seasonal? Full seasonal is dense; show zoomed inset or clean full
    axes[2].plot(stl.seasonal.index, stl.seasonal, color=SECONDARY, linewidth=0.6)
    axes[2].set_ylabel("Weekly\nSeasonal")
    axes[3].plot(stl.resid.index, stl.resid, color=ACCENT, linewidth=0.7)
    axes[3].axhline(0, color="#333", linewidth=0.8, linestyle="--")
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Date")
    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "13_ts_decomposition.png", dpi=220)
    plt.close(fig)

    # Compute variance share explained by seasonal/trend/residual
    var_total = np.var(s_imp - s_imp.mean())
    diagnostics["stl_strength"] = {
        "trend_strength": round(float(max(0.0, 1.0 - np.var(stl.resid) / np.var(stl.trend + stl.resid))), 4),
        "seasonal_strength": round(float(max(0.0, 1.0 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))), 4),
        "residual_std": round(float(np.std(stl.resid, ddof=1)), 2),
        "total_std": round(float(np.sqrt(var_total)), 2),
    }

    with open(TABLES_DIR / "ts_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)

    return diagnostics


# ==============================================================================
# FORECASTING MODELS (Strictly univariate, non-negative finite forecasts)
# ==============================================================================


def _validate_forecast(preds: np.ndarray) -> np.ndarray:
    preds = np.asarray(preds, dtype=float)
    if not np.all(np.isfinite(preds)):
        raise ValueError(f"Non-finite forecast generated: {preds}")
    return np.clip(preds, 0.0, None)


def fit_predict_seasonal_naive(
    train_raw: pd.Series,
    train_imp: pd.Series,
    steps: int = HORIZON,
    season: int = SEASONAL_PERIOD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mandatory Seasonal Naive baseline: Forecast(t) = Actual(t - 7).

    Uses actual observed values whenever available; only falls back to the causal
    imputed value if Actual(t - 7) itself fell inside a confirmed sensor outage.
    Prediction intervals use empirical 1-week-ahead seasonal naive residual SD.
    """
    preds = np.empty(steps, dtype=float)
    for h in range(steps):
        idx_pos = len(train_raw) - season + h
        raw_val = train_raw.iloc[idx_pos]
        preds[h] = float(raw_val) if pd.notna(raw_val) else float(train_imp.iloc[idx_pos])
    preds = _validate_forecast(preds)

    # Empirical residual SD from the trailing 1 year of valid lag-7 errors
    s_recent = train_raw.tail(365)
    errs = (s_recent - s_recent.shift(season)).dropna()
    resid_sd = float(errs.std(ddof=1)) if len(errs) >= 14 else float(train_imp.diff(season).dropna().std(ddof=1))
    lower = np.clip(preds - 1.96 * resid_sd, 0.0, None)
    upper = preds + 1.96 * resid_sd
    return preds, lower, upper


def fit_predict_same_weekday_4w_mean(
    train_raw: pd.Series,
    train_imp: pd.Series,
    steps: int = HORIZON,
    weeks: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean of the last 4 observed occurrences of the same weekday (strictly causal)."""
    preds = np.empty(steps, dtype=float)
    for h in range(steps):
        vals = []
        for k in range(1, weeks + 1):
            pos = len(train_raw) - 7 * k + h
            if pos >= 0:
                v = train_raw.iloc[pos]
                vals.append(float(v) if pd.notna(v) else float(train_imp.iloc[pos]))
        preds[h] = float(np.mean(vals))
    preds = _validate_forecast(preds)

    # Historical residual SD of this estimator
    hist_errs = []
    for t in range(7 * weeks, len(train_raw)):
        if pd.notna(train_raw.iloc[t]):
            lags = [train_imp.iloc[t - 7 * k] for k in range(1, weeks + 1)]
            hist_errs.append(train_raw.iloc[t] - np.mean(lags))
    resid_sd = float(np.std(hist_errs[-365:], ddof=1)) if len(hist_errs) >= 14 else float(np.std(hist_errs, ddof=1))
    lower = np.clip(preds - 1.96 * resid_sd, 0.0, None)
    upper = preds + 1.96 * resid_sd
    return preds, lower, upper


def fit_predict_holt_winters(
    train_imp: pd.Series,
    steps: int = HORIZON,
    trend: Optional[str] = None,
    damped_trend: bool = False,
    n_sim: int = 1000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Additive Holt-Winters Exponential Smoothing with weekly seasonality (s=7)."""
    model = ExponentialSmoothing(
        train_imp.astype(float),
        trend=trend,
        damped_trend=damped_trend if trend is not None else False,
        seasonal="add",
        seasonal_periods=SEASONAL_PERIOD,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True)
    preds = _validate_forecast(fit.forecast(steps).values)

    # Empirical residual-based 95% intervals scaled lightly or simulated paths
    try:
        sim = fit.simulate(
            nsimulations=steps,
            repetitions=n_sim,
            error="add",
            rng=np.random.default_rng(seed),
        )
        lower = np.clip(np.quantile(sim.values, 0.025, axis=1), 0.0, None)
        upper = np.clip(np.quantile(sim.values, 0.975, axis=1), 0.0, None)
    except Exception:
        resid_sd = float(np.std(fit.resid.dropna(), ddof=1))
        h_scale = np.sqrt(np.arange(1, steps + 1))
        lower = np.clip(preds - 1.96 * resid_sd * (0.85 + 0.15 * h_scale), 0.0, None)
        upper = preds + 1.96 * resid_sd * (0.85 + 0.15 * h_scale)
    return preds, lower, upper


def fit_predict_sarima(
    train_imp: pd.Series,
    order: Tuple[int, int, int],
    seasonal_order: Tuple[int, int, int, int],
    steps: int = HORIZON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Fit SARIMAX (univariate) and generate point forecast + analytical 95% PI."""
    model = SARIMAX(
        train_imp.astype(float),
        order=order,
        seasonal_order=seasonal_order,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fit = model.fit(disp=False, maxiter=200)
    fc = fit.get_forecast(steps=steps)
    preds = _validate_forecast(fc.predicted_mean.values)
    ci = fc.conf_int(alpha=0.05)
    lower = np.clip(ci.iloc[:, 0].values.astype(float), 0.0, None)
    upper = np.clip(ci.iloc[:, 1].values.astype(float), 0.0, None)

    lb = acorr_ljungbox(fit.resid.dropna(), lags=[7, 14], return_df=True)
    meta = {
        "aic": round(float(fit.aic), 2),
        "bic": round(float(fit.bic), 2),
        "converged": bool(fit.mle_retvals.get("converged", True)),
        "ljungbox_p_lag7": round(float(lb["lb_pvalue"].iloc[0]), 4),
        "ljungbox_p_lag14": round(float(lb["lb_pvalue"].iloc[1]), 4),
        "resid_mean": round(float(fit.resid.mean()), 2),
        "resid_std": round(float(fit.resid.std(ddof=1)), 2),
    }
    return preds, lower, upper, meta


MODEL_REGISTRY = [
    "Seasonal Naive (Lag 7)",
    "4-Week Same-Weekday Mean",
    "Holt-Winters (Add, No Trend)",
    "Holt-Winters (Add, Damped)",
    "SARIMA(0,1,1)(0,1,1,7)",
    "SARIMA(1,1,1)(0,1,1,7)",
]


def _predict_single_model(
    model_name: str,
    train_raw: pd.Series,
    train_imp: pd.Series,
    steps: int = HORIZON,
    n_sim: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[Dict[str, object]]]:
    if model_name == "Seasonal Naive (Lag 7)":
        p, lo, hi = fit_predict_seasonal_naive(train_raw, train_imp, steps=steps)
        return p, lo, hi, None
    if model_name == "4-Week Same-Weekday Mean":
        p, lo, hi = fit_predict_same_weekday_4w_mean(train_raw, train_imp, steps=steps, weeks=4)
        return p, lo, hi, None
    if model_name == "Holt-Winters (Add, No Trend)":
        p, lo, hi = fit_predict_holt_winters(train_imp, steps=steps, trend=None, damped_trend=False, n_sim=n_sim)
        return p, lo, hi, None
    if model_name == "Holt-Winters (Add, Damped)":
        p, lo, hi = fit_predict_holt_winters(train_imp, steps=steps, trend="add", damped_trend=True, n_sim=n_sim)
        return p, lo, hi, None
    if model_name == "SARIMA(0,1,1)(0,1,1,7)":
        p, lo, hi, meta = fit_predict_sarima(train_imp, (0, 1, 1), (0, 1, 1, 7), steps=steps)
        return p, lo, hi, meta
    if model_name == "SARIMA(1,1,1)(0,1,1,7)":
        p, lo, hi, meta = fit_predict_sarima(train_imp, (1, 1, 1), (0, 1, 1, 7), steps=steps)
        return p, lo, hi, meta
    raise ValueError(f"Unknown model: {model_name}")


def run_rolling_origin_validation(
    daily_series: pd.Series,
    last_validation_end: pd.Timestamp = CUTOFF_DATE,
    n_folds: int = 8,
    horizon: int = HORIZON,
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Perform strict chronological rolling-origin validation across n_folds weekly windows.

    Inside EVERY fold:
    - Training ends strictly at `origin`.
    - Causal same-weekday median imputation is applied ONLY on `daily_series[:origin]`.
    - Predictions are generated for `origin + 1 day` through `origin + horizon days`.
    - Outage days (NaN actuals) remain NaN and are excluded when scoring metrics.
    """
    model_list = models or MODEL_REGISTRY
    s_full = daily_series.loc[:last_validation_end].copy()
    records = []

    for fold_idx in range(n_folds, 0, -1):
        val_end = last_validation_end - pd.Timedelta(days=(fold_idx - 1) * horizon)
        val_start = val_end - pd.Timedelta(days=horizon - 1)
        origin = val_start - pd.Timedelta(days=1)

        train_raw = s_full.loc[:origin].copy()
        train_imp, _ = causal_weekday_impute(train_raw, window_weeks=4)
        val_dates = pd.date_range(val_start, val_end, freq="D")
        actuals = s_full.reindex(val_dates).values.astype(float)

        fold_number = n_folds - fold_idx + 1
        for m_name in model_list:
            preds, lo, hi, meta = _predict_single_model(
                m_name, train_raw, train_imp, steps=horizon, n_sim=400
            )
            for h_idx, d in enumerate(val_dates):
                records.append(
                    {
                        "Fold": fold_number,
                        "Origin_Date": origin.date(),
                        "Forecast_Date": d.date(),
                        "Horizon_Day": h_idx + 1,
                        "Model": m_name,
                        "Actual": actuals[h_idx],
                        "Predicted": preds[h_idx],
                        "Lower_95": lo[h_idx],
                        "Upper_95": hi[h_idx],
                        "Error": (preds[h_idx] - actuals[h_idx]) if pd.notna(actuals[h_idx]) else np.nan,
                    }
                )
    return pd.DataFrame(records)


def run_forecasting_pipeline(save_outputs: bool = True) -> Dict[str, object]:
    """Execute diagnostics, rolling validation, model selection, final forecast, and charts."""
    configure_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FORECASTS_DIR.mkdir(parents=True, exist_ok=True)

    daily = pd.read_csv(
        PROCESSED_DIR / "fremont_daily_total_2023_2026.csv",
        index_col="Date",
        parse_dates=True,
    )
    # Enforce hard cutoff (defensive check!)
    daily = daily.loc[:CUTOFF_DATE].copy()
    assert daily.index.max() == CUTOFF_DATE, "Cutoff date mismatch!"
    s_daily = daily["Total"].copy()  # NaNs preserved for outage days

    # 1. Time Series Diagnostics
    diagnostics = run_time_series_diagnostics(s_daily)

    # 2. Primary Chronological Rolling-Origin Validation: final 8 weekly windows ending 2026-11-30
    print("Running primary 8-fold rolling-origin validation (ending 2026-11-30)...")
    val_primary = run_rolling_origin_validation(
        s_daily, last_validation_end=CUTOFF_DATE, n_folds=8, horizon=HORIZON
    )
    comp_primary = build_comparison_table(val_primary)

    # 3. Robustness Validation: 8 completely intact weekly windows ending 2026-11-12 (before Nov outage)
    print("Running robustness 8-fold validation (fully intact weeks ending 2026-11-12)...")
    val_pre_outage = run_rolling_origin_validation(
        s_daily, last_validation_end=pd.Timestamp("2026-11-12"), n_folds=8, horizon=HORIZON
    )
    comp_pre_outage = build_comparison_table(val_pre_outage)

    # Select best model based on lowest RMSE (with MAE tie-break) on primary validation windows
    selected_model = str(comp_primary.iloc[0]["Model"])
    print(f"\nPrimary Validation Ranking (8 folds ending 2026-11-30):")
    print(comp_primary.to_string(index=False))
    print(f"\nRobustness Check (8 intact folds ending 2026-11-12):")
    print(comp_pre_outage.to_string(index=False))
    print(f"\nSelected Model (lowest primary RMSE): {selected_model}")

    # 4. Also inspect residual diagnostics of SARIMA models on full history through 2026-11-30
    full_train_raw = s_daily.loc[:CUTOFF_DATE].copy()
    full_train_imp, _ = causal_weekday_impute(full_train_raw, window_weeks=4)

    model_diagnostics = {}
    for m_name in ["SARIMA(0,1,1)(0,1,1,7)", "SARIMA(1,1,1)(0,1,1,7)"]:
        _, _, _, meta = _predict_single_model(m_name, full_train_raw, full_train_imp, steps=HORIZON)
        model_diagnostics[m_name] = meta

    # 5. Generate final 7-day forecast (2026-12-01 to 2026-12-07)
    fc_dates = pd.date_range(FORECAST_START, FORECAST_END, freq="D")
    assert len(fc_dates) == 7

    sel_pred, sel_lo, sel_hi, sel_meta = _predict_single_model(
        selected_model, full_train_raw, full_train_imp, steps=HORIZON, n_sim=5000
    )
    sn_pred, sn_lo, sn_hi = fit_predict_seasonal_naive(
        full_train_raw, full_train_imp, steps=HORIZON
    )

    # Verify all candidate forecasts for transparency table
    all_fc_rows = []
    for m_name in MODEL_REGISTRY:
        p, lo, hi, _ = _predict_single_model(
            m_name, full_train_raw, full_train_imp, steps=HORIZON, n_sim=2000
        )
        for i, d in enumerate(fc_dates):
            all_fc_rows.append(
                {
                    "Forecast_Date": str(d.date()),
                    "Day_of_Week": d.day_name(),
                    "Model": m_name,
                    "Predicted_Raw": round(float(p[i]), 2),
                    "Predicted_Rounded": int(np.rint(p[i])),
                    "Lower_95": int(np.rint(lo[i])),
                    "Upper_95": int(np.rint(hi[i])),
                }
            )
    all_fc_df = pd.DataFrame(all_fc_rows)

    # Required output format: outputs/forecasts/daily_forecast.csv
    forecast_df = pd.DataFrame(
        {
            "Forecast_Date": [str(d.date()) for d in fc_dates],
            "Day_of_Week": [d.day_name() for d in fc_dates],
            "Selected_Model": selected_model,
            "Predicted_Total": np.rint(sel_pred).astype(int),
            "Predicted_Total_Float": np.round(sel_pred, 2),
            "Seasonal_Naive_Prediction": np.rint(sn_pred).astype(int),
            "Lower_Interval": np.rint(sel_lo).astype(int),
            "Upper_Interval": np.rint(sel_hi).astype(int),
        }
    )

    # Strict QA assertions
    assert len(forecast_df) == 7
    assert np.all(np.isfinite(forecast_df["Predicted_Total"].values))
    assert (forecast_df["Predicted_Total"] >= 0).all()
    assert (forecast_df["Seasonal_Naive_Prediction"] >= 0).all()
    assert (forecast_df["Lower_Interval"] <= forecast_df["Predicted_Total"]).all()
    assert (forecast_df["Upper_Interval"] >= forecast_df["Predicted_Total"]).all()

    # Add interpretations to comparison table
    best_rmse = float(comp_primary.iloc[0]["RMSE"])
    sn_rmse = float(comp_primary.loc[comp_primary["Model"] == "Seasonal Naive (Lag 7)", "RMSE"].iloc[0])
    interps = []
    for _, row in comp_primary.iterrows():
        diff_sn = (row["RMSE"] - sn_rmse) / sn_rmse * 100.0
        if row["Model"] == selected_model:
            interps.append(f"Selected (lowest RMSE; {diff_sn:+.1f}% vs. Seasonal Naive)")
        elif row["Model"] == "Seasonal Naive (Lag 7)":
            interps.append("Mandatory baseline (t-7 same weekday)")
        else:
            interps.append(f"{diff_sn:+.1f}% RMSE vs. Seasonal Naive")
    comp_primary["Interpretation"] = interps

    # Per-fold MAE breakdown
    fold_rows = []
    for (fold_num, m_name), grp in val_primary.groupby(["Fold", "Model"]):
        eg = grp[grp["Actual"].notna()]
        m = compute_all_metrics(eg["Actual"].values, eg["Predicted"].values)
        fold_rows.append(
            {
                "Fold": int(fold_num),
                "Window_Start": str(grp["Forecast_Date"].min()),
                "Window_End": str(grp["Forecast_Date"].max()),
                "N_Scored_Days": int(m["n_eval"]),
                "Model": m_name,
                "MAE": round(m["MAE"], 2),
                "RMSE": round(m["RMSE"], 2),
                "MAPE": round(m["MAPE"], 2),
            }
        )
    fold_summary = pd.DataFrame(fold_rows)

    if save_outputs:
        forecast_df.to_csv(FORECASTS_DIR / "daily_forecast.csv", index=False)
        all_fc_df.to_csv(FORECASTS_DIR / "daily_forecast_all_models.csv", index=False)
        comp_primary.to_csv(TABLES_DIR / "daily_model_comparison.csv", index=False)
        comp_pre_outage.to_csv(TABLES_DIR / "daily_model_comparison_pre_outage.csv", index=False)
        val_primary.to_csv(TABLES_DIR / "daily_validation_predictions.csv", index=False)
        fold_summary.to_csv(TABLES_DIR / "daily_validation_by_fold.csv", index=False)

    # ==========================================================
    # FORECASTING CHARTS
    # ==========================================================

    # Chart 14: Rolling-origin validation (last 8 weeks) — Actual vs Selected vs Seasonal Naive
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    val_sn = val_primary[val_primary["Model"] == "Seasonal Naive (Lag 7)"].copy()
    val_sel = val_primary[val_primary["Model"] == selected_model].copy()
    val_sn["dt"] = pd.to_datetime(val_sn["Forecast_Date"])
    val_sel["dt"] = pd.to_datetime(val_sel["Forecast_Date"])

    ax.plot(val_sn["dt"], val_sn["Actual"], marker="o", color="#111111", linewidth=2.0, markersize=4.5, label="Actual (complete days)")
    ax.plot(val_sn["dt"], val_sn["Predicted"], linestyle="--", marker="s", color=MUTED, linewidth=1.5, markersize=3.5, label="Seasonal Naive (Lag 7)")
    if selected_model != "Seasonal Naive (Lag 7)":
        ax.plot(val_sel["dt"], val_sel["Predicted"], marker="^", color=ACCENT, linewidth=1.9, markersize=4.2, label=f"Selected: {selected_model}")

    # Shade outage window Nov 13-18
    ax.axvspan(pd.Timestamp("2026-11-12 12:00"), pd.Timestamp("2026-11-18 12:00"), color="#E74C3C", alpha=0.12, label="Outage excluded from scoring (Nov 13–18)")
    ax.set_title("Chronological 8-Week Rolling-Origin Validation (Oct 6 – Nov 30, 2026)")
    ax.set_xlabel("Validation Date")
    ax.set_ylabel("Daily Total Crossings")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=25, ha="right")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "14_model_validation_folds.png", dpi=220)
    plt.close(fig)

    # Chart 15: Final 7-Day Historical vs Forecast Chart
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    hist_recent = daily.loc["2026-10-15":"2026-11-30", "Total"]
    ax.plot(hist_recent.index, hist_recent.values, marker="o", markersize=3.5, color=PRIMARY, linewidth=1.8, label="Historical actuals (complete days)")
    # Mark Nov 13-18 outage
    ax.axvspan(pd.Timestamp("2026-11-12 12:00"), pd.Timestamp("2026-11-18 12:00"), color="#E74C3C", alpha=0.11, label="Sensor outage (Nov 13–18, excluded)")
    # Highlight Thanksgiving Nov 26
    ax.annotate("Thanksgiving\n(765)", xy=(pd.Timestamp("2026-11-26"), 765), xytext=(pd.Timestamp("2026-11-22"), 420),
                arrowprops=dict(arrowstyle="->", color="#555"), fontsize=8, ha="center")
    # Cutoff line
    ax.axvline(pd.Timestamp("2026-11-30 12:00"), color="#333333", linestyle=":", linewidth=1.5, label="Cutoff: 30 Nov 2026")
    # Forecast curve + 95% PI
    ax.fill_between(fc_dates, sel_lo, sel_hi, color=ACCENT, alpha=0.18, label="95% prediction interval")
    ax.plot(fc_dates, sel_pred, marker="o", markersize=5.5, color=ACCENT, linewidth=2.2, label=f"Selected: {selected_model}")
    if selected_model != "Seasonal Naive (Lag 7)":
        ax.plot(fc_dates, sn_pred, marker="s", markersize=4.2, color=TEAL, linestyle="--", linewidth=1.6, label="Seasonal Naive (Lag 7)")
    # Annotate point predictions neatly
    for d, val in zip(fc_dates, np.rint(sel_pred).astype(int)):
        ax.text(d, val + 180, f"{val:,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=ACCENT)

    ax.set_title("Fremont Bridge Daily Bicycle Crossings: Recent History & 7-Day Forecast (Dec 1–7, 2026)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Total Crossings")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=25, ha="right")
    ax.set_ylim(bottom=0, top=max(float(hist_recent.max()), float(sel_hi.max())) * 1.12)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "15_daily_forecast_dec2026.png", dpi=220)
    plt.close(fig)

    # Chart 16: Model Comparison Bar Chart (MAE, RMSE, MAPE)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    short_labels = [
        m.replace("Seasonal Naive (Lag 7)", "Seasonal\nNaive (t-7)")
         .replace("4-Week Same-Weekday Mean", "4-Week\nWeekday Mean")
         .replace("Holt-Winters (Add, No Trend)", "HW Additive\n(No Trend)")
         .replace("Holt-Winters (Add, Damped)", "HW Additive\n(Damped)")
         .replace("SARIMA(0,1,1)(0,1,1,7)", "SARIMA\n(0,1,1)(0,1,1,7)")
         .replace("SARIMA(1,1,1)(0,1,1,7)", "SARIMA\n(1,1,1)(0,1,1,7)")
        for m in comp_primary["Model"]
    ]
    bar_colors = [TEAL if m == selected_model else (ACCENT if m == "Seasonal Naive (Lag 7)" else SECONDARY) for m in comp_primary["Model"]]

    for ax, metric, title in zip(axes, ["MAE", "RMSE", "MAPE"], ["MAE (Crossings)", "RMSE (Crossings)", "MAPE (%)"]):
        bars = ax.barh(short_labels[::-1], comp_primary[metric].values[::-1], color=bar_colors[::-1], height=0.62)
        for b in bars:
            w = b.get_width()
            fmt = f"{w:.1f}%" if metric == "MAPE" else f"{w:,.0f}"
            ax.text(w + comp_primary[metric].max() * 0.02, b.get_y() + b.get_height() / 2, fmt, va="center", fontsize=8.5, fontweight="bold")
        ax.set_title(f"Primary 8-Fold {title}")
        ax.set_xlim(0, comp_primary[metric].max() * 1.24)
        ax.set_xlabel(title)
    fig.suptitle("Daily Forecasting Model Comparison (Lower is Better; Green = Selected)", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "16_model_comparison_metrics.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "cutoff_date": str(CUTOFF_DATE.date()),
        "forecast_dates": [str(d.date()) for d in fc_dates],
        "selected_model": selected_model,
        "diagnostics": diagnostics,
        "sarima_fit_diagnostics": model_diagnostics,
        "comparison_primary": comp_primary.to_dict(orient="records"),
        "comparison_pre_outage_robustness": comp_pre_outage.to_dict(orient="records"),
        "final_forecast": forecast_df.to_dict(orient="records"),
    }
    with open(TABLES_DIR / "daily_forecasting_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_forecasting_pipeline(save_outputs=True)
    print("\nFinal 7-Day Forecast (2026-12-01 to 2026-12-07):")
    print(pd.DataFrame(res["final_forecast"]).to_string(index=False))
