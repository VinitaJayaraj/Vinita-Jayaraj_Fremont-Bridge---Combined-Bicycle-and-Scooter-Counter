"""Strengthened validation variability, horizon error profile, and residual diagnostics.

Produces:
  - outputs/tables/daily_model_fold_variability.csv
  - outputs/tables/daily_horizon_error_profile.csv
  - outputs/tables/daily_residual_diagnostics.json
  - outputs/charts/18_residual_diagnostics.png
  - outputs/charts/19_fold_variability_boxplot.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import (
    CHART_DPI,
    CHARTS_DIR,
    COLOR_ACCENT,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TEAL,
    CUTOFF_DATE,
    DAILY_TOTAL_PATH,
    TABLES_DIR,
)
from data_cleaning import causal_weekday_impute

warnings.filterwarnings("ignore")


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 11.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "font.family": "DejaVu Sans",
        }
    )


def run_enhanced_diagnostics() -> dict:
    configure_style()
    fold_df = pd.read_csv(TABLES_DIR / "daily_validation_by_fold.csv")
    val_df = pd.read_csv(TABLES_DIR / "daily_validation_predictions.csv")
    daily_df = pd.read_csv(DAILY_TOTAL_PATH, index_col="Date", parse_dates=True).loc[:CUTOFF_DATE]

    # 1. Per-fold variability & fold win count (lowest RMSE in each fold)
    winners = fold_df.loc[fold_df.groupby("Fold")["RMSE"].idxmin(), "Model"].value_counts().to_dict()
    var_rows = []
    for m_name, grp in fold_df.groupby("Model", sort=False):
        var_rows.append(
            {
                "Model": m_name,
                "Folds_Won_RMSE": int(winners.get(m_name, 0)),
                "Mean_MAE": round(float(grp["MAE"].mean()), 2),
                "SD_MAE": round(float(grp["MAE"].std(ddof=1)), 2),
                "Median_MAE": round(float(grp["MAE"].median()), 2),
                "Mean_RMSE": round(float(grp["RMSE"].mean()), 2),
                "SD_RMSE": round(float(grp["RMSE"].std(ddof=1)), 2),
                "Median_RMSE": round(float(grp["RMSE"].median()), 2),
                "Min_RMSE": round(float(grp["RMSE"].min()), 2),
                "Max_RMSE": round(float(grp["RMSE"].max()), 2),
                "Mean_MAPE": round(float(grp["MAPE"].mean()), 2),
            }
        )
    var_df = pd.DataFrame(var_rows).sort_values(["Mean_RMSE", "Mean_MAE"]).reset_index(drop=True)
    var_df.to_csv(TABLES_DIR / "daily_model_fold_variability.csv", index=False)

    # 2. Error growth by forecast horizon (h = 1..7)
    scored = val_df[val_df["Actual"].notna()].copy()
    scored["AbsErr"] = (scored["Predicted"] - scored["Actual"]).abs()
    scored["SqErr"] = (scored["Predicted"] - scored["Actual"]) ** 2
    horizon_rows = []
    for (m_name, h), grp in scored.groupby(["Model", "Horizon_Day"]):
        horizon_rows.append(
            {
                "Model": m_name,
                "Horizon_Day": int(h),
                "N_Scored": int(len(grp)),
                "MAE": round(float(grp["AbsErr"].mean()), 2),
                "RMSE": round(float(np.sqrt(grp["SqErr"].mean())), 2),
            }
        )
    horizon_df = pd.DataFrame(horizon_rows)
    horizon_df.to_csv(TABLES_DIR / "daily_horizon_error_profile.csv", index=False)

    # 3. Full residual diagnostics for selected SARIMA(0,1,1)(0,1,1,7) vs (1,1,1)(0,1,1,7)
    s_imp, _ = causal_weekday_impute(daily_df["Total"], window_weeks=4)
    fit_011 = SARIMAX(
        s_imp.astype(float),
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 7),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    fit_111 = SARIMAX(
        s_imp.astype(float),
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, 7),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)

    def summarize_resids(fit, label):
        r = fit.resid.iloc[14:].dropna()
        lb = acorr_ljungbox(r, lags=[7, 14, 21, 28], return_df=True)
        jb_stat, jb_p = stats.jarque_bera(r)
        return {
            "model": label,
            "n_residuals": int(len(r)),
            "mean": round(float(r.mean()), 2),
            "std": round(float(r.std(ddof=1)), 2),
            "skewness": round(float(stats.skew(r)), 3),
            "kurtosis_excess": round(float(stats.kurtosis(r)), 3),
            "jarque_bera_stat": round(float(jb_stat), 2),
            "jarque_bera_p": float(jb_p),
            "ljung_box_p": {
                f"lag_{int(lag)}": round(float(p), 4)
                for lag, p in zip(lb.index, lb["lb_pvalue"])
            },
            "resid_acf_lag7": round(float(r.autocorr(lag=7)), 4),
            "resid_acf_lag14": round(float(r.autocorr(lag=14)), 4),
        }

    resid_report = {
        "SARIMA(0,1,1)(0,1,1,7)": summarize_resids(fit_011, "SARIMA(0,1,1)(0,1,1,7)"),
        "SARIMA(1,1,1)(0,1,1,7)": summarize_resids(fit_111, "SARIMA(1,1,1)(0,1,1,7)"),
    }
    with open(TABLES_DIR / "daily_residual_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(resid_report, f, indent=2)

    # Chart 18: 2x2 Residual & Horizon Diagnostics (Selected SARIMA(0,1,1)(0,1,1,7))
    r_sel = fit_011.resid.iloc[14:].dropna()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6))

    axes[0, 0].plot(r_sel.index, r_sel.values, color=COLOR_SECONDARY, linewidth=0.75, alpha=0.85)
    axes[0, 0].axhline(0, color="#222", linestyle="--", linewidth=1.0)
    axes[0, 0].set_title("SARIMA(0,1,1)(0,1,1,7) Residuals Over Time")
    axes[0, 0].set_ylabel("Residual (Crossings)")
    axes[0, 0].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    plot_acf(r_sel, lags=28, ax=axes[0, 1], color=COLOR_PRIMARY)
    axes[0, 1].set_title("Residual ACF (Checking Weekly Lags 7, 14, 21, 28)")
    axes[0, 1].set_xlabel("Lag (Days)")

    sns.histplot(r_sel, bins=40, stat="density", color=COLOR_TEAL, alpha=0.65, ax=axes[1, 0], label="Residuals")
    xg = np.linspace(r_sel.min(), r_sel.max(), 200)
    axes[1, 0].plot(xg, stats.norm.pdf(xg, r_sel.mean(), r_sel.std(ddof=1)), color=COLOR_ACCENT, linewidth=2.0, label="Normal fit")
    axes[1, 0].set_title(f"Residual Distribution (mean={r_sel.mean():.1f}, SD={r_sel.std(ddof=1):.0f})")
    axes[1, 0].set_xlabel("Residual (Crossings)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend(fontsize=8.5)

    for m_label, color, marker in [
        ("SARIMA(0,1,1)(0,1,1,7)", COLOR_TEAL, "o"),
        ("Holt-Winters (Add, Damped)", COLOR_SECONDARY, "s"),
        ("Seasonal Naive (Lag 7)", COLOR_ACCENT, "^"),
    ]:
        h_sub = horizon_df[horizon_df["Model"] == m_label]
        axes[1, 1].plot(h_sub["Horizon_Day"], h_sub["RMSE"], marker=marker, linewidth=2.0, color=color, label=m_label)
    axes[1, 1].set_title("Validation RMSE by Forecast Horizon (h = 1 to 7 Days)")
    axes[1, 1].set_xlabel("Forecast Horizon (Days Ahead)")
    axes[1, 1].set_ylabel("RMSE (Crossings)")
    axes[1, 1].set_xticks(range(1, 8))
    axes[1, 1].set_ylim(bottom=0)
    axes[1, 1].legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "18_residual_diagnostics.png", dpi=CHART_DPI)
    plt.close(fig)

    # Chart 19: Fold-by-fold RMSE Variability Boxplot
    short_map = {
        "Seasonal Naive (Lag 7)": "Seasonal\nNaive (t-7)",
        "4-Week Same-Weekday Mean": "4-Week\nWeekday Mean",
        "Holt-Winters (Add, No Trend)": "HW Add.\n(No Trend)",
        "Holt-Winters (Add, Damped)": "HW Add.\n(Damped)",
        "SARIMA(0,1,1)(0,1,1,7)": "SARIMA\n(0,1,1)(0,1,1,7)",
        "SARIMA(1,1,1)(0,1,1,7)": "SARIMA\n(1,1,1)(0,1,1,7)",
    }
    order = [short_map[m] for m in var_df["Model"]]
    plot_df = fold_df.copy()
    plot_df["Model_Short"] = plot_df["Model"].map(short_map)

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    sns.boxplot(
        data=plot_df, x="Model_Short", y="RMSE", order=order,
        color="#D4E6F1", width=0.55,
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": COLOR_ACCENT},
        ax=ax,
    )
    sns.stripplot(
        data=plot_df, x="Model_Short", y="RMSE", order=order,
        color=COLOR_PRIMARY, size=5.5, alpha=0.8, jitter=0.12, ax=ax,
    )
    ax.set_title("Cross-Fold RMSE Variability Across 8 Rolling-Origin Validation Windows")
    ax.set_xlabel("")
    ax.set_ylabel("Fold RMSE (Crossings/Day)")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "19_fold_variability_boxplot.png", dpi=CHART_DPI)
    plt.close(fig)

    return {
        "fold_variability": var_df.to_dict(orient="records"),
        "residuals": resid_report,
    }


if __name__ == "__main__":
    out = run_enhanced_diagnostics()
    print("Fold Variability (Primary 8 Windows):")
    print(pd.DataFrame(out["fold_variability"]).to_string(index=False))
    print("\nResidual Diagnostics:")
    print(json.dumps(out["residuals"], indent=2))
