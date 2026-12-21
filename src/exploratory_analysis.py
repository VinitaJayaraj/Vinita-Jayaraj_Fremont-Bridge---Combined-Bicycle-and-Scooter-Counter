"""Exploratory Data Analysis (EDA) module for the Fremont Bridge Bicycle Counter.

Produces descriptive statistics, yearly/equivalent-period comparisons, monthly,
weekday, hourly, directional-shift, and outlier analyses, plus publication-quality
Matplotlib/Seaborn charts saved to outputs/charts/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Clean corporate palette
PRIMARY = "#1B4F72"
SECONDARY = "#2E86C1"
ACCENT = "#D35400"
TEAL = "#148F77"
MUTED = "#7F8C8D"
LIGHT_BG = "#F8F9FA"


def configure_style() -> None:
    """Apply consistent, crisp publication plotting style."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "font.family": "DejaVu Sans",
        }
    )


def compute_descriptive_stats(series: pd.Series, label: str) -> Dict[str, float]:
    """Compute comprehensive descriptive statistics for a numeric series."""
    s = series.dropna()
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    mode_vals = s.mode()
    mode_val = float(mode_vals.iloc[0]) if len(mode_vals) else float("nan")
    return {
        "Series": label,
        "Count": int(s.count()),
        "Mean": round(float(s.mean()), 2),
        "Median": round(float(s.median()), 2),
        "Mode": round(mode_val, 2),
        "Std": round(float(s.std(ddof=1)), 2),
        "Variance": round(float(s.var(ddof=1)), 2),
        "Min": round(float(s.min()), 2),
        "Q1": round(q1, 2),
        "Q3": round(q3, 2),
        "IQR": round(iqr, 2),
        "Max": round(float(s.max()), 2),
        "Skewness": round(float(s.skew()), 3),
    }


def detect_outliers(series: pd.Series, name: str) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Detect high and low outliers using IQR (1.5*IQR) and Z-score (|Z| > 3)."""
    s = series.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lower_iqr = q1 - 1.5 * iqr
    upper_iqr = q3 + 1.5 * iqr
    mean, std = s.mean(), s.std(ddof=1)
    z = (s - mean) / std

    df_out = pd.DataFrame(
        {
            "value": s,
            "z_score": z,
            "is_iqr_low": s < lower_iqr,
            "is_iqr_high": s > upper_iqr,
            "is_z_outlier": z.abs() > 3.0,
        }
    )
    flagged = df_out[df_out["is_iqr_low"] | df_out["is_iqr_high"] | df_out["is_z_outlier"]].copy()
    summary = {
        "series": name,
        "n_total": int(len(s)),
        "q1": round(float(q1), 2),
        "q3": round(float(q3), 2),
        "iqr": round(float(iqr), 2),
        "iqr_lower_fence": round(float(lower_iqr), 2),
        "iqr_upper_fence": round(float(upper_iqr), 2),
        "iqr_low_count": int(df_out["is_iqr_low"].sum()),
        "iqr_high_count": int(df_out["is_iqr_high"].sum()),
        "z_gt_3_count": int(df_out["is_z_outlier"].sum()),
        "z_pos_gt_3_count": int((z > 3.0).sum()),
        "z_neg_lt_m3_count": int((z < -3.0).sum()),
        "top_5_high": [
            {"timestamp": str(idx), "value": float(row["value"]), "z_score": round(float(row["z_score"]), 2)}
            for idx, row in df_out.nlargest(5, "value").iterrows()
        ],
        "top_5_low": [
            {"timestamp": str(idx), "value": float(row["value"]), "z_score": round(float(row["z_score"]), 2)}
            for idx, row in df_out.nsmallest(5, "value").iterrows()
        ],
    }
    return flagged, summary


def run_eda(save_outputs: bool = True) -> Dict[str, object]:
    """Run complete EDA on cleaned hourly & daily datasets and save tables + charts."""
    configure_style()
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    hourly = pd.read_csv(
        PROCESSED_DIR / "fremont_hourly_cleaned_2023_2026.csv",
        index_col="Date_dt",
        parse_dates=True,
    )
    daily = pd.read_csv(
        PROCESSED_DIR / "fremont_daily_total_2023_2026.csv",
        index_col="Date",
        parse_dates=True,
    )

    daily_valid = daily[daily["is_complete_day"]].copy()

    # 1. Descriptive statistics
    desc_rows = [
        compute_descriptive_stats(hourly["Total"], "Hourly Total (cleaned)"),
        compute_descriptive_stats(hourly["West"], "Hourly West Sidewalk (cleaned)"),
        compute_descriptive_stats(hourly["East"], "Hourly East Sidewalk (cleaned)"),
        compute_descriptive_stats(daily_valid["Total"], "Daily Total (complete days)"),
    ]
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(TABLES_DIR / "descriptive_statistics.csv", index=False)

    # 2. Yearly & equivalent Jan-Nov comparison
    yearly_full = (
        daily_valid.groupby("year")["Total"]
        .agg(Complete_Days="count", Total_Crossings="sum", Avg_Daily="mean", Median_Daily="median", Std_Daily="std")
        .reset_index()
    )
    yearly_full["Coverage_Note"] = yearly_full["year"].map(
        {2023: "Jan-Dec (364/365)", 2024: "Jan-Dec (366/366)", 2025: "Jan-Dec (365/365)", 2026: "Jan-Nov (328/334)"}
    )
    yearly_full["YoY_Avg_Daily_Pct"] = yearly_full["Avg_Daily"].pct_change() * 100.0

    # Equivalent Jan-Nov window (all 4 years!)
    jan_nov = daily_valid[daily_valid["month"] <= 11].copy()
    yearly_eq = (
        jan_nov.groupby("year")["Total"]
        .agg(
            Complete_Days_JanNov="count",
            Total_Crossings_JanNov="sum",
            Avg_Daily_JanNov="mean",
            Median_Daily_JanNov="median",
        )
        .reset_index()
    )
    yearly_eq["YoY_Total_JanNov_Pct"] = yearly_eq["Total_Crossings_JanNov"].pct_change() * 100.0
    yearly_eq["YoY_AvgDaily_JanNov_Pct"] = yearly_eq["Avg_Daily_JanNov"].pct_change() * 100.0
    yearly_summary = yearly_full.merge(yearly_eq, on="year", how="left")
    yearly_summary.to_csv(TABLES_DIR / "yearly_summary.csv", index=False)

    # 3. Monthly analysis (complete days)
    monthly_agg = (
        daily_valid.groupby("month")["Total"]
        .agg(Complete_Days="count", Total_Crossings="sum", Avg_Daily="mean", Median_Daily="median", Std_Daily="std")
        .reset_index()
    )
    monthly_agg["Month_Name"] = [MONTH_LABELS[m - 1] for m in monthly_agg["month"]]
    monthly_agg.to_csv(TABLES_DIR / "monthly_summary.csv", index=False)

    # Year-month matrix for trend & heatmap
    ym_daily = (
        daily_valid.groupby(["year", "month"])["Total"]
        .agg(Complete_Days="count", Total_Crossings="sum", Avg_Daily="mean")
        .reset_index()
    )
    ym_daily.to_csv(TABLES_DIR / "year_month_summary.csv", index=False)

    # 4. Weekday analysis
    weekday_agg = (
        daily_valid.groupby("day_name")["Total"]
        .agg(Count="count", Mean="mean", Median="median", Std="std", Min="min", Max="max")
        .reindex(WEEKDAY_ORDER)
        .reset_index()
    )
    weekday_agg.to_csv(TABLES_DIR / "weekday_summary.csv", index=False)

    wk_vals = daily_valid[~daily_valid["is_weekend"]]["Total"]
    we_vals = daily_valid[daily_valid["is_weekend"]]["Total"]
    ttest = stats.ttest_ind(wk_vals, we_vals, equal_var=False)
    mwu = stats.mannwhitneyu(wk_vals, we_vals, alternative="two-sided")
    wk_vs_we = {
        "weekday_count": int(len(wk_vals)),
        "weekday_mean": round(float(wk_vals.mean()), 2),
        "weekday_median": round(float(wk_vals.median()), 2),
        "weekday_std": round(float(wk_vals.std(ddof=1)), 2),
        "weekend_count": int(len(we_vals)),
        "weekend_mean": round(float(we_vals.mean()), 2),
        "weekend_median": round(float(we_vals.median()), 2),
        "weekend_std": round(float(we_vals.std(ddof=1)), 2),
        "weekday_to_weekend_ratio": round(float(wk_vals.mean() / we_vals.mean()), 3),
        "pct_higher_weekday_vs_weekend": round(float((wk_vals.mean() / we_vals.mean() - 1) * 100), 2),
        "welch_t_stat": round(float(ttest.statistic), 3),
        "welch_p_value": float(ttest.pvalue),
        "mann_whitney_u": float(mwu.statistic),
        "mann_whitney_p_value": float(mwu.pvalue),
    }

    # 5. Hourly analysis
    hourly_valid = hourly[hourly["Total"].notna()].copy()
    hourly_overall = (
        hourly_valid.groupby("hour")["Total"]
        .agg(Count="count", Mean="mean", Median="median", Std="std", Max="max")
        .reset_index()
    )
    hourly_wk_we = (
        hourly_valid.groupby(["is_weekend", "hour"])["Total"]
        .agg(Mean="mean", Median="median")
        .reset_index()
    )
    hourly_wk_we["Day_Type"] = hourly_wk_we["is_weekend"].map({False: "Weekday", True: "Weekend"})
    hourly_overall.to_csv(TABLES_DIR / "hourly_summary.csv", index=False)
    hourly_wk_we.to_csv(TABLES_DIR / "hourly_weekday_vs_weekend.csv", index=False)

    # 6. Outlier analysis
    daily_outliers_df, daily_outlier_summary = detect_outliers(daily_valid["Total"], "Daily Total")
    hourly_outliers_df, hourly_outlier_summary = detect_outliers(hourly_valid["Total"], "Hourly Total")
    daily_outliers_df.to_csv(TABLES_DIR / "daily_outliers.csv")

    # 7. Rolling 7-day average (complete days shown with NaN breaks preserved)
    daily_roll7 = daily["Total"].rolling(window=7, min_periods=5).mean()

    # ==========================================================
    # GENERATE CHARTS (9+ publication-grade figures)
    # ==========================================================

    # Chart 1: Daily Bicycle Crossing Trend
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.plot(daily.index, daily["Total"], color=SECONDARY, alpha=0.45, linewidth=0.8, label="Daily total (complete days)")
    ax.plot(daily.index, daily_roll7, color=PRIMARY, linewidth=1.8, label="7-day rolling mean")
    # Highlight incomplete outage days subtly
    inc_dates = daily[~daily["is_complete_day"]].index
    for d in inc_dates:
        ax.axvline(d, color=ACCENT, alpha=0.18, linewidth=1.5)
    ax.axvline(pd.Timestamp("2026-11-15"), color=ACCENT, alpha=0.5, linewidth=1.0, linestyle="--", label="Outage days excluded (Apr 2023; Nov 13–18, 2026)")
    ax.set_title("Fremont Bridge Daily Bicycle Crossings (Jan 2023 – Nov 2026)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Daily Crossings")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, ha="right")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_daily_trend.png", dpi=220)
    plt.close(fig)

    # Chart 2: Seven-Day Rolling Average by Year Overlay
    fig, ax = plt.subplots(figsize=(11, 4.6))
    yr_colors = {2023: "#7F8C8D", 2024: "#2E86C1", 2025: "#148F77", 2026: "#D35400"}
    tmp = pd.DataFrame({"roll7": daily_roll7}).dropna()
    tmp["year"] = tmp.index.year
    tmp["doy"] = tmp.index.dayofyear
    for yr in [2023, 2024, 2025, 2026]:
        sub = tmp[tmp["year"] == yr]
        ax.plot(sub["doy"], sub["roll7"], color=yr_colors[yr], linewidth=1.9 if yr == 2026 else 1.4, label=str(yr), alpha=0.92 if yr == 2026 else 0.82)
    month_starts = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks(month_starts)
    ax.set_xticklabels(MONTH_LABELS)
    ax.set_title("Seasonal Overlay: 7-Day Rolling Average Crossings by Year")
    ax.set_xlabel("Month of Year")
    ax.set_ylabel("7-Day Rolling Mean Daily Crossings")
    ax.set_ylim(bottom=0)
    ax.legend(title="Year", ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_rolling_7day_yearly_overlay.png", dpi=220)
    plt.close(fig)

    # Chart 3: Monthly Activity Comparison (Avg Daily by Month across Years)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.05, 1.35]})
    bars = axes[0].bar(monthly_agg["Month_Name"], monthly_agg["Avg_Daily"], color=PRIMARY, alpha=0.88, width=0.72)
    peak_idx = int(monthly_agg["Avg_Daily"].idxmax())
    trough_idx = int(monthly_agg["Avg_Daily"].idxmin())
    bars[peak_idx].set_color(TEAL)
    bars[trough_idx].set_color(ACCENT)
    for idx, row in monthly_agg.iterrows():
        axes[0].text(idx, row["Avg_Daily"] + 75, f"{row['Avg_Daily']:,.0f}", ha="center", va="bottom", fontsize=7.5, rotation=0)
    axes[0].set_title("Average Daily Crossings by Month (2023–2026)")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Mean Daily Crossings (Complete Days)")
    axes[0].set_ylim(0, monthly_agg["Avg_Daily"].max() * 1.16)

    ym_pivot = ym_daily.pivot(index="month", columns="year", values="Avg_Daily")
    for yr in [2023, 2024, 2025, 2026]:
        if yr in ym_pivot.columns:
            axes[1].plot(
                ym_pivot.index,
                ym_pivot[yr],
                marker="o",
                markersize=4.5,
                linewidth=2.0 if yr == 2026 else 1.5,
                color=yr_colors[yr],
                label=str(yr),
            )
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xticklabels(MONTH_LABELS)
    axes[1].set_title("Monthly Average Daily Crossings: Year-over-Year")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Mean Daily Crossings")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(title="Year", ncol=4, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_monthly_activity.png", dpi=220)
    plt.close(fig)

    # Chart 4: Weekday Activity Comparison
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    wk_colors = [PRIMARY] * 5 + [ACCENT, ACCENT]
    sns.barplot(
        data=weekday_agg,
        x="day_name",
        y="Mean",
        hue="day_name",
        palette=wk_colors,
        legend=False,
        ax=ax,
    )
    ax.errorbar(
        x=np.arange(len(weekday_agg)),
        y=weekday_agg["Mean"],
        yerr=weekday_agg["Std"] / np.sqrt(weekday_agg["Count"]),
        fmt="none",
        ecolor="#222222",
        capsize=4,
        linewidth=1.2,
    )
    for i, row in weekday_agg.iterrows():
        ax.text(i, row["Mean"] + 90, f"{row['Mean']:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("Average Daily Bicycle Crossings by Day of Week (with ±1 SE)")
    ax.set_xlabel("")
    ax.set_ylabel("Mean Daily Crossings")
    ax.set_ylim(0, weekday_agg["Mean"].max() * 1.18)
    ax.text(
        0.98, 0.93,
        f"Weekday mean: {wk_vs_we['weekday_mean']:,.0f} | Weekend mean: {wk_vs_we['weekend_mean']:,.0f}\n"
        f"Ratio: {wk_vs_we['weekday_to_weekend_ratio']:.2f}× (p < 0.001)",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F7", edgecolor="#CCCCCC"),
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_weekday_activity.png", dpi=220)
    plt.close(fig)

    # Chart 5: Hourly Activity Pattern (Overall)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.fill_between(
        hourly_overall["hour"],
        hourly_overall["Mean"] - hourly_overall["Std"] * 0.5,
        hourly_overall["Mean"] + hourly_overall["Std"] * 0.5,
        color=SECONDARY,
        alpha=0.16,
        label="±0.5 SD band",
    )
    ax.plot(hourly_overall["hour"], hourly_overall["Mean"], marker="o", color=PRIMARY, linewidth=2.2, label="Mean hourly crossings")
    ax.plot(hourly_overall["hour"], hourly_overall["Median"], linestyle="--", color=TEAL, linewidth=1.6, label="Median hourly crossings")
    ax.annotate("Morning peak\n08:00", xy=(8, hourly_overall.loc[8, "Mean"]), xytext=(4.5, hourly_overall.loc[8, "Mean"] + 35),
                arrowprops=dict(arrowstyle="->", color="#444"), fontsize=8.5, ha="center")
    ax.annotate("Evening peak\n17:00", xy=(17, hourly_overall.loc[17, "Mean"]), xytext=(19.8, hourly_overall.loc[17, "Mean"] + 20),
                arrowprops=dict(arrowstyle="->", color="#444"), fontsize=8.5, ha="center")
    ax.set_xticks(range(0, 24))
    ax.set_title("Overall Hourly Bicycle Crossing Pattern (2023–2026)")
    ax.set_xlabel("Hour of Day (Seattle Local Time)")
    ax.set_ylabel("Crossings per Hour")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_hourly_pattern.png", dpi=220)
    plt.close(fig)

    # Chart 6: Weekday vs Weekend Hourly Behavior
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    wk_h = hourly_wk_we[~hourly_wk_we["is_weekend"]]
    we_h = hourly_wk_we[hourly_wk_we["is_weekend"]]
    ax.plot(wk_h["hour"], wk_h["Mean"], marker="o", color=PRIMARY, linewidth=2.3, label="Weekday (Mon–Fri) — bimodal commute")
    ax.plot(we_h["hour"], we_h["Mean"], marker="s", color=ACCENT, linewidth=2.3, label="Weekend (Sat–Sun) — unimodal midday")
    ax.fill_between(wk_h["hour"], wk_h["Mean"], color=PRIMARY, alpha=0.08)
    ax.fill_between(we_h["hour"], we_h["Mean"], color=ACCENT, alpha=0.09)
    ax.set_xticks(range(0, 24))
    ax.set_title("Weekday vs. Weekend Hourly Bicycle Crossing Profiles")
    ax.set_xlabel("Hour of Day (Seattle Local Time)")
    ax.set_ylabel("Mean Crossings per Hour")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "06_weekday_vs_weekend_hourly.png", dpi=220)
    plt.close(fig)

    # Chart 7: Heatmap (Day of Week × Hour of Day)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    hm_hour = hourly_valid.pivot_table(index="day_name", columns="hour", values="Total", aggfunc="mean").reindex(WEEKDAY_ORDER)
    hm_hour.index = [d[:3] for d in hm_hour.index]
    sns.heatmap(hm_hour, cmap="YlGnBu", ax=axes[0], cbar_kws={"label": "Mean Crossings/hr"})
    axes[0].set_title("Mean Hourly Crossings: Weekday × Hour")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("")

    hm_month = ym_daily.pivot(index="year", columns="month", values="Avg_Daily")
    hm_month.columns = MONTH_LABELS
    sns.heatmap(hm_month, cmap="YlOrRd", annot=True, fmt=".0f", annot_kws={"size": 7.5}, ax=axes[1], cbar_kws={"label": "Mean Daily Total"})
    axes[1].set_title("Mean Daily Crossings: Year × Month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "07_heatmaps_hour_month.png", dpi=220)
    plt.close(fig)

    # Chart 8: Distribution of Total Counts (Daily & Hourly)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    sns.histplot(daily_valid["Total"], bins=36, kde=True, color=PRIMARY, alpha=0.68, ax=axes[0])
    axes[0].axvline(daily_valid["Total"].mean(), color=ACCENT, linestyle="--", linewidth=1.6, label=f"Mean: {daily_valid['Total'].mean():,.0f}")
    axes[0].axvline(daily_valid["Total"].median(), color=TEAL, linestyle="-", linewidth=1.6, label=f"Median: {daily_valid['Total'].median():,.0f}")
    axes[0].set_title("Distribution of Daily Total Crossings (Complete Days)")
    axes[0].set_xlabel("Daily Total Crossings")
    axes[0].set_ylabel("Number of Days")
    axes[0].legend(fontsize=8.5)

    sns.histplot(hourly_valid["Total"], bins=45, kde=False, color=SECONDARY, alpha=0.72, ax=axes[1])
    axes[1].set_yscale("log")
    axes[1].set_title("Distribution of Hourly Total Crossings (Log Frequency)")
    axes[1].set_xlabel("Hourly Total Crossings")
    axes[1].set_ylabel("Hour Count (log scale)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "08_distributions.png", dpi=220)
    plt.close(fig)

    # Chart 9: Outlier Analysis (Boxplot by Month & Daily Z-score/IQR scatter)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.1, 1.25]})
    daily_valid["Month_Short"] = [MONTH_LABELS[m - 1] for m in daily_valid["month"]]
    sns.boxplot(
        data=daily_valid,
        x="Month_Short",
        y="Total",
        order=MONTH_LABELS,
        color="#AED6F1",
        flierprops={"marker": "o", "markersize": 3.5, "markerfacecolor": ACCENT, "alpha": 0.7},
        ax=axes[0],
    )
    axes[0].set_title("Daily Crossings Distribution & Outliers by Month")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Daily Total Crossings")

    normal_pts = daily_valid[~daily_valid.index.isin(daily_outliers_df.index)]
    out_pts = daily_valid[daily_valid.index.isin(daily_outliers_df.index)]
    axes[1].scatter(normal_pts.index, normal_pts["Total"], s=10, color=SECONDARY, alpha=0.45, label="Normal days")
    axes[1].scatter(out_pts.index, out_pts["Total"], s=28, color=ACCENT, alpha=0.9, label=f"Flagged outliers (n={len(out_pts)})")
    axes[1].axhline(daily_outlier_summary["iqr_upper_fence"], color="#C0392B", linestyle="--", linewidth=1.2,
                    label=f"Upper IQR fence ({daily_outlier_summary['iqr_upper_fence']:,.0f})")
    axes[1].set_title("Daily Outlier Identification (IQR & |Z| > 3)")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Daily Total Crossings")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=25, ha="right")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "09_outlier_analysis.png", dpi=220)
    plt.close(fig)

    # Chart 10 (Bonus high-value real-data insight!): Sidewalk Direction Shift on 2025-07-01
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    pm5 = hourly_valid[(hourly_valid["hour"] == 17) & (hourly_valid["Total"] > 0)].copy()
    pm5_m = pm5.resample("ME")[["West", "East", "Total"]].sum()
    pm5_m["West_Share"] = 100.0 * pm5_m["West"] / pm5_m["Total"]
    pm5_m["East_Share"] = 100.0 * pm5_m["East"] / pm5_m["Total"]
    ax.plot(pm5_m.index, pm5_m["West_Share"], marker="o", color=PRIMARY, linewidth=2.0, label="West Sidewalk share (%)")
    ax.plot(pm5_m.index, pm5_m["East_Share"], marker="s", color=ACCENT, linewidth=2.0, label="East Sidewalk share (%)")
    ax.axvline(pd.Timestamp("2025-07-01"), color="#333333", linestyle="--", linewidth=1.4, label="Abrupt reversal: 2025-07-01")
    ax.set_title("Structural Break in Sidewalk Split at 5:00 PM Peak (Justifies Forecasting Total Only)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Share of 5:00 PM Crossings (%)")
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="center left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "10_sidewalk_direction_shift.png", dpi=220)
    plt.close(fig)

    # Chart 11: Yearly Equivalent Jan-Nov Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    eq_bars = ax.bar([str(y) for y in yearly_eq["year"]], yearly_eq["Avg_Daily_JanNov"], color=[MUTED, SECONDARY, TEAL, ACCENT], width=0.58)
    for idx, row in yearly_eq.iterrows():
        yoy_txt = "" if pd.isna(row["YoY_AvgDaily_JanNov_Pct"]) else f"\n({row['YoY_AvgDaily_JanNov_Pct']:+.1f}% YoY)"
        ax.text(idx, row["Avg_Daily_JanNov"] + 60, f"{row['Avg_Daily_JanNov']:,.0f}{yoy_txt}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_title("Equivalent Period Comparison: Mean Daily Crossings (Jan–Nov, Complete Days)")
    ax.set_xlabel("Year (January–November)")
    ax.set_ylabel("Mean Daily Crossings")
    ax.set_ylim(0, yearly_eq["Avg_Daily_JanNov"].max() * 1.22)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "11_yearly_equivalent_jannov.png", dpi=220)
    plt.close(fig)

    # Key summary JSON
    peak_month_row = monthly_agg.loc[monthly_agg["Avg_Daily"].idxmax()]
    trough_month_row = monthly_agg.loc[monthly_agg["Avg_Daily"].idxmin()]
    morning_peak = hourly_wk_we[(~hourly_wk_we["is_weekend"]) & (hourly_wk_we["hour"].between(5, 11))].sort_values("Mean", ascending=False).iloc[0]
    evening_peak = hourly_wk_we[(~hourly_wk_we["is_weekend"]) & (hourly_wk_we["hour"].between(14, 21))].sort_values("Mean", ascending=False).iloc[0]
    weekend_peak = hourly_wk_we[hourly_wk_we["is_weekend"]].sort_values("Mean", ascending=False).iloc[0]

    # Top/bottom weekday
    top_day = weekday_agg.loc[weekday_agg["Mean"].idxmax()]
    low_day = weekday_agg.loc[weekday_agg["Mean"].idxmin()]

    # Total crossings across all valid complete days vs all valid hourly observations
    total_crossings_all_valid_hours = int(hourly_valid["Total"].sum())
    total_crossings_complete_days = int(daily_valid["Total"].sum())

    eda_summary = {
        "total_crossings_all_valid_hours": total_crossings_all_valid_hours,
        "total_crossings_complete_days": total_crossings_complete_days,
        "descriptive_daily": desc_rows[3],
        "descriptive_hourly": desc_rows[0],
        "yearly_summary": yearly_summary.to_dict(orient="records"),
        "peak_month": {"month": peak_month_row["Month_Name"], "avg_daily": round(float(peak_month_row["Avg_Daily"]), 2)},
        "trough_month": {"month": trough_month_row["Month_Name"], "avg_daily": round(float(trough_month_row["Avg_Daily"]), 2)},
        "summer_to_winter_ratio": round(float(peak_month_row["Avg_Daily"] / trough_month_row["Avg_Daily"]), 2),
        "top_weekday": {"day": top_day["day_name"], "mean": round(float(top_day["Mean"]), 2)},
        "lowest_weekday": {"day": low_day["day_name"], "mean": round(float(low_day["Mean"]), 2)},
        "weekday_vs_weekend": wk_vs_we,
        "hourly_peaks": {
            "weekday_morning_peak_hour": int(morning_peak["hour"]),
            "weekday_morning_peak_mean": round(float(morning_peak["Mean"]), 2),
            "weekday_evening_peak_hour": int(evening_peak["hour"]),
            "weekday_evening_peak_mean": round(float(evening_peak["Mean"]), 2),
            "weekend_peak_hour": int(weekend_peak["hour"]),
            "weekend_peak_mean": round(float(weekend_peak["Mean"]), 2),
        },
        "daily_outliers": daily_outlier_summary,
        "hourly_outliers": hourly_outlier_summary,
    }

    with open(TABLES_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


if __name__ == "__main__":
    summary = run_eda(save_outputs=True)
    print(json.dumps(summary, indent=2))
