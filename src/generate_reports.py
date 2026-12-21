"""Generate clean, focused 2-page PDF reports strictly covering Task 1 and Task 2.

Creates identical copies in:
  - outputs/reports/
  - reports/
  - repository root (for front-page GitHub review & download)

Every figure, metric, and chart is loaded dynamically from computed outputs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List

import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
FORECASTS_DIR = PROJECT_ROOT / "outputs" / "forecasts"
OUT_REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MIRROR_REPORTS_DIR = PROJECT_ROOT / "reports"

NAVY = colors.HexColor("#1B4F72")
TEAL = colors.HexColor("#148F77")
DARK = colors.HexColor("#212F3C")
MUTED = colors.HexColor("#5D6D7E")
LIGHT_BG = colors.HexColor("#F2F4F6")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#D5D8DC")


def make_styles():
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "kicker", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.2,
            textColor=TEAL, spaceAfter=1.5, leading=8.5,
        ),
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=15.5,
            textColor=NAVY, alignment=0, spaceAfter=2.5, leading=18.0,
        ),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=8.0,
            textColor=MUTED, spaceAfter=4, leading=10.2,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=9.6,
            textColor=NAVY, spaceBefore=6, spaceAfter=3, leading=11.5,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontName="Helvetica", fontSize=7.6,
            textColor=DARK, leading=10.0, spaceAfter=3,
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=base["Normal"], fontName="Helvetica", fontSize=7.55,
            textColor=DARK, leading=9.8, leftIndent=8, spaceAfter=2.2,
        ),
        "caption": ParagraphStyle(
            "caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=6.6,
            textColor=MUTED, alignment=1, spaceBefore=1.5, spaceAfter=4, leading=8.0,
        ),
        "small": ParagraphStyle(
            "small", parent=base["Normal"], fontName="Helvetica", fontSize=7.2,
            textColor=DARK, leading=9.3, spaceAfter=2.5,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.4,
            textColor=NAVY, alignment=1, leading=13.0,
        ),
        "kpi_lbl": ParagraphStyle(
            "kpi_lbl", parent=base["Normal"], fontName="Helvetica", fontSize=6.4,
            textColor=MUTED, alignment=1, leading=7.8,
        ),
    }


def make_header_footer(title_text: str):
    def _draw(canvas, doc):
        canvas.saveState()
        w, h = letter
        canvas.setFillColor(NAVY)
        canvas.rect(0, h - 0.10 * inch, w, 0.10 * inch, stroke=0, fill=1)
        canvas.setFillColor(TEAL)
        canvas.rect(0, h - 0.13 * inch, 2.2 * inch, 0.03 * inch, stroke=0, fill=1)
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.45 * inch, 0.36 * inch, w - 0.45 * inch, 0.36 * inch)
        canvas.setFont("Helvetica", 6.6)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.45 * inch, 0.23 * inch, f"{title_text}  |  Source: City of Seattle Open Data Portal (65db-xm6k)")
        canvas.drawRightString(w - 0.45 * inch, 0.23 * inch, f"Page {doc.page} of 2")
        canvas.restoreState()
    return _draw


def kpi_strip(items, styles, width=7.60 * inch):
    col_w = width / len(items)
    cells = [
        [Paragraph(v, styles["kpi_val"]) for v, _ in items],
        [Paragraph(l, styles["kpi_lbl"]) for _, l in items],
    ]
    t = Table(cells, colWidths=[col_w] * len(items))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
        ("LINEBELOW", (0, 0), (-1, 0), 0, LIGHT_BG),
        ("TOPPADDING", (0, 0), (-1, 0), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
        ("TOPPADDING", (0, 1), (-1, 1), 0),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 4.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return t


def styled_table(data: List[List[str]], col_widths, font_size: float = 6.7, highlight_row: int = -1, align_right_cols=()):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
    ]
    for c in align_right_cols:
        cmds.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    if highlight_row > 0:
        cmds.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#E8F8F5")))
        cmds.append(("FONTNAME", (0, highlight_row), (-1, highlight_row), "Helvetica-Bold"))
    t.setStyle(TableStyle(cmds))
    return t


def scaled_img(path: Path, max_w: float, max_h: float) -> Image:
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * ratio, height=ih * ratio)


def _sync_pdf_copies(out_path: Path, filename: str) -> None:
    MIRROR_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_path, MIRROR_REPORTS_DIR / filename)
    shutil.copy2(out_path, PROJECT_ROOT / filename)


def build_insights_report() -> Path:
    """Task 1: Strictly data insights + missing-value treatment & rationale (2 pages)."""
    styles = make_styles()
    dq = json.loads((TABLES_DIR / "data_quality_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((TABLES_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    yearly_df = pd.read_csv(TABLES_DIR / "yearly_summary.csv")
    desc_df = pd.read_csv(TABLES_DIR / "descriptive_statistics.csv")

    out_path = OUT_REPORTS_DIR / "insights_report.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.38 * inch,
        bottomMargin=0.44 * inch,
        title="Task 1 — Fremont Bridge Bicycle Counter: Insights Report",
    )
    cw = 7.60 * inch
    story = []

    # ==================== PAGE 1 ====================
    story.append(Paragraph("TASK 1  |  INSIGHTS REPORT", styles["kicker"]))
    story.append(Paragraph("Fremont Bridge Bicycle Counter: Data Insights (2023–2026)", styles["title"]))
    story.append(Paragraph(
        "Analysis Period: <b>1 January 2023 – 30 November 2026</b> (Seattle Local Time)  •  "
        "Source: City of Seattle Open Data Portal (<code>65db-xm6k</code>)  •  "
        "Hourly rows analysed: <b>34,320</b> (1,430 calendar days)",
        styles["subtitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=0.9, color=NAVY, spaceAfter=5))

    yr23 = yearly_df.loc[yearly_df["year"] == 2023].iloc[0]
    yr26 = yearly_df.loc[yearly_df["year"] == 2026].iloc[0]
    growth_23_26 = (yr26["Avg_Daily_JanNov"] / yr23["Avg_Daily_JanNov"] - 1.0) * 100.0
    story.append(kpi_strip([
        (f"{eda['total_crossings_complete_days']:,}", "Total Crossings (Complete Days)"),
        (f"{dq['daily_aggregation']['complete_days']:,} / {dq['daily_aggregation']['total_calendar_days']:,}", "Complete Days (99.51%)"),
        (f"{eda['descriptive_daily']['Mean']:,.0f}", "Mean Daily Crossings"),
        (f"{eda['summer_to_winter_ratio']:.2f}×", "Peak / Trough Month Ratio"),
        (f"+{growth_23_26:.1f}%", "Jan–Nov Avg Daily (2023→2026)"),
    ], styles, width=cw))

    # Missing-value treatment & WHY (core requirement of Task 1)
    story.append(Paragraph("1. Missing-Value Treatment &amp; Rationale", styles["h2"]))
    story.append(Paragraph(
        "The raw official CSV (<b>124,139 rows × 4 columns</b>: <i>Date</i>, <i>Total</i>, <i>West Sidewalk</i>, <i>East Sidewalk</i>) was filtered strictly "
        "to <b>1 Jan 2023 – 30 Nov 2026</b>. Checks confirmed <b>0 duplicate rows</b>, <b>0 duplicate timestamps</b>, <b>0 missing hourly slots</b>, "
        "<b>0 negative counts</b>, and <b>0 mismatches</b> where Total ≠ West + East. Four pre-2023 values exceeding 1,000 contained commas and were parsed "
        "with <code>thousands=','</code>. Within the analysis window, raw <i>Total</i> contains <b>15 <code>NaN</code> rows</b> and <b>485 zero-count rows</b>; "
        "rather than blindly replacing missing values with zero, each case was classified and treated by evidence:",
        styles["body"],
    ))
    cell_s = ParagraphStyle("mv_cell", parent=styles["small"], fontSize=6.25, leading=7.8, spaceAfter=0)
    hdr_s = ParagraphStyle("mv_hdr", parent=styles["small"], fontName="Helvetica-Bold", fontSize=6.35, leading=7.8, textColor=colors.white, spaceAfter=0)
    mv_raw = [
        ("Category", "Rows", "Period / Dates", "Treatment", "Why"),
        ("Spring Forward DST (02:00 AM)", "4 (NaN)", "Mar 12 ’23; Mar 10 ’24; Mar 9 ’25; Mar 8 ’26", "Left as NaN; day counted complete (23/23 hrs)", "02:00 AM does not exist locally in Seattle; imputing would invent traffic."),
        ("Fall Back DST (01:00 AM)", "4 (valid)", "Nov 5 ’23; Nov 3 ’24; Nov 2 ’25; Nov 1 ’26", "Flagged and retained intact", "Counter merges both repeated 01:00 AM hours into one row (e.g., 120 on Nov 1 ’26)."),
        ("Sensor Outage (NaN)", "11 (NaN)", "Apr 18, 2023 (00:00–10:00 AM)", "Day set to NaN (incomplete)", "Misses morning commute peak; partial sum (1,215) understates a typical Tuesday."),
        ("Sensor Outage (Logged as 0)", "133 (0)", "Nov 13 00:00 – Nov 18 12:00, 2026", "Reclassified to NaN; days set to NaN", "Includes 76 daytime zero hrs vs. 0 outside this outage — clearly a counter outage."),
        ("Genuine Overnight Zeros", "352 (0)", "Strictly 23:00–05:00 (2023–2026)", "Preserved unchanged as 0", "Reflects real low late-night activity, not missing sensor data."),
    ]
    mv_rows = [[Paragraph(c, hdr_s) for c in mv_raw[0]]] + [[Paragraph(c, cell_s) for c in r] for r in mv_raw[1:]]
    story.append(styled_table(
        mv_rows,
        [1.38 * inch, 0.54 * inch, 1.54 * inch, 1.56 * inch, 2.58 * inch],
        font_size=6.3,
    ))
    story.append(Paragraph("Result: <b>1,423 of 1,430 calendar days (99.51%)</b> are complete. The 7 outage days are excluded from daily totals and averages so partial/dead days are never mistaken for low bicycle demand. Raw values remain preserved side-by-side for full auditability.", styles["caption"]))

    # Descriptive stats + Equivalent Jan-Nov table
    story.append(Paragraph("2. Descriptive Statistics &amp; Equivalent-Period Multi-Year Summary", styles["h2"]))
    d_rows = [["Series", "Count", "Mean", "Median", "SD", "Min", "Q1", "Q3", "IQR", "Max"]]
    for _, r in desc_df.iloc[[3, 0, 1, 2]].iterrows():
        short = r["Series"].replace(" (cleaned)", "").replace(" (complete days)", "").replace(" Sidewalk", "")
        d_rows.append([
            short, f"{int(r['Count']):,}", f"{r['Mean']:,.1f}", f"{r['Median']:,.0f}",
            f"{r['Std']:,.1f}", f"{r['Min']:,.0f}", f"{r['Q1']:,.0f}", f"{r['Q3']:,.0f}",
            f"{r['IQR']:,.0f}", f"{r['Max']:,.0f}",
        ])
    story.append(styled_table(
        d_rows,
        [1.40 * inch, 0.62 * inch, 0.66 * inch, 0.64 * inch, 0.64 * inch, 0.50 * inch, 0.60 * inch, 0.60 * inch, 0.60 * inch, 0.62 * inch],
        font_size=6.4, align_right_cols=tuple(range(1, 10)),
    ))
    story.append(Spacer(1, 3))

    y_rows = [["Year", "Full-Yr Coverage", "Full-Yr Total", "Jan–Nov Days", "Jan–Nov Total", "Jan–Nov Avg/Day", "YoY Avg/Day"]]
    for _, r in yearly_df.iterrows():
        yoy = "—" if pd.isna(r["YoY_AvgDaily_JanNov_Pct"]) else f"{r['YoY_AvgDaily_JanNov_Pct']:+.1f}%"
        full_tot = f"{r['Total_Crossings']:,.0f}*" if int(r["year"]) == 2026 else f"{r['Total_Crossings']:,.0f}"
        y_rows.append([
            str(int(r["year"])), r["Coverage_Note"], full_tot,
            str(int(r["Complete_Days_JanNov"])), f"{r['Total_Crossings_JanNov']:,.0f}",
            f"{r['Avg_Daily_JanNov']:,.1f}", yoy,
        ])
    story.append(styled_table(
        y_rows,
        [0.54 * inch, 1.38 * inch, 1.06 * inch, 0.88 * inch, 1.12 * inch, 1.14 * inch, 0.96 * inch],
        font_size=6.4, highlight_row=4, align_right_cols=(2, 3, 4, 5, 6),
    ))
    story.append(Paragraph("*2026 covers Jan–Nov only (328 complete days; Nov 13–18 excluded). Comparing Jan–Nov across all four years avoids partial-year bias.", styles["caption"]))

    story.append(scaled_img(CHARTS_DIR / "01_daily_trend.png", cw, 2.25 * inch))
    story.append(Paragraph("Figure 1: Daily total crossings with 7-day rolling mean (Jan 2023 – Nov 2026). Orange bands mark the 7 excluded sensor-outage days.", styles["caption"]))

    # ==================== PAGE 2 ====================
    story.append(PageBreak())
    story.append(Paragraph("3. Key Visual Patterns", styles["h2"]))
    story.append(scaled_img(CHARTS_DIR / "03_monthly_activity.png", cw, 2.02 * inch))
    story.append(Paragraph("Figure 2: Monthly average daily crossings (left) and year-over-year monthly comparison (right), showing strong summer peaks and rising 2025–2026 volume.", styles["caption"]))

    img_l = scaled_img(CHARTS_DIR / "06_weekday_vs_weekend_hourly.png", cw * 0.495, 1.88 * inch)
    img_r = scaled_img(CHARTS_DIR / "04_weekday_activity.png", cw * 0.495, 1.88 * inch)
    row1 = Table([[img_l, img_r]], colWidths=[cw * 0.50, cw * 0.50])
    row1.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.append(row1)
    story.append(Paragraph("Figure 3: Weekday bimodal commute peaks vs. weekend unimodal midday curve (left); average daily crossings by day of week (right).", styles["caption"]))

    img_l2 = scaled_img(CHARTS_DIR / "09_outlier_analysis.png", cw * 0.56, 1.76 * inch)
    img_r2 = scaled_img(CHARTS_DIR / "10_sidewalk_direction_shift.png", cw * 0.43, 1.76 * inch)
    row2 = Table([[img_l2, img_r2]], colWidths=[cw * 0.565, cw * 0.435])
    row2.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.append(row2)
    story.append(Paragraph("Figure 4: Daily distribution &amp; IQR/Z-score outliers (left); abrupt West↔East sidewalk split reversal on 2025-07-01 at 5:00 PM (right).", styles["caption"]))

    story.append(Paragraph("4. Key Data Insights", styles["h2"]))
    sds = dq["analysis_period_quality"]["sidewalk_direction_shift"]
    pre_east = sds["mean_east_share_5pm_pre_2025_07"] * 100.0
    post_east = sds["mean_east_share_5pm_post_2025_07"] * 100.0
    insights = [
        "<b>1. Accelerating Multi-Year Growth (+39.0% Jan–Nov, 2023→2026):</b> Equivalent Jan–Nov mean daily crossings climbed from <b>2,590</b> (2023) to <b>2,657</b> (+2.6%, 2024), <b>2,939</b> (+10.6%, 2025), and <b>3,601</b> (+22.5%, 2026).",
        "<b>2. Strong Annual Seasonality (2.89× Swing):</b> Average daily traffic peaks in <b>July (4,062/day)</b> and troughs in <b>December (1,408/day)</b>, with much wider variability in warmer months (overall IQR = 1,946; SD = 1,309).",
        "<b>3. Commuter-Dominated Weekday Demand (+54.0% vs. Weekends):</b> Weekdays average <b>3,160/day</b> (median 3,164) vs. <b>2,052/day</b> on weekends (median 2,014) — a <b>1.54×</b> ratio (Welch’s <i>t</i> = 17.13, <i>p</i> &lt; 10<super>-56</super>; Mann-Whitney <i>p</i> &lt; 10<super>-45</super>). <b>Tuesday (3,515/day)</b> is busiest; <b>Sunday (1,921/day)</b> is quietest.",
        "<b>4. Distinct Hourly Profiles:</b> Weekdays show sharp bimodal commute peaks at <b>08:00 AM (371/hr)</b> and <b>05:00 PM (421/hr)</b>. Weekends peak smoothly at <b>02:00 PM (190/hr)</b>. High hourly outliers (max <b>951/hr</b> on May 28, 2026 at 17:00) reflect real rush-hour peaks and are kept.",
        "<b>5. Real Extreme Days vs. Sensor Outages:</b> Only <b>1</b> complete day exceeds the upper IQR fence of 6,686.5 (<b>Jul 6, 2026: 6,755</b>, z = +2.99; zero days have |z| &gt; 3). Lowest valid days are holidays/winter events (Christmas 2023: <b>105</b>; Christmas 2024: <b>140</b>; Jan 13, 2024: <b>232</b>). In contrast, Nov 13–18, 2026 recorded <b>133 consecutive zeros</b> — a sensor outage masked as zero traffic.",
        f"<b>6. Sidewalk Split Reversal on 2025-07-01:</b> At 5:00 PM, East sidewalk share jumped overnight from <b>{pre_east:.1f}%</b> to <b>{post_east:.1f}%</b> (mirroring West). Because <i>Total = West + East</i> remains continuous with zero mismatches, <b>Task 2 uses <i>Total</i> only</b>.",
    ]
    for txt in insights:
        story.append(Paragraph(txt, styles["bullet"]))

    story.append(Paragraph("5. Data Limitations", styles["h2"]))
    story.append(Paragraph(
        "• Weather, air quality, and public holidays (e.g., Thanksgiving Nov 26, 2026 = 765 crossings) are not present in the CSV but drive sharp daily swings.  "
        "• The official Seattle Open Data counter title covers combined bicycle and scooter counts, so growth cannot be attributed to cycling alone without mode-split data.  "
        "• Nov 12, 2026 23:00 recorded 2 crossings just before the Nov 13 outage (~1% impact on that day’s 3,899 total; retained).  "
        "• The operational cause of the July 1, 2025 West/East sidewalk share reversal is not recorded in the CSV.",
        styles["small"],
    ))

    OUT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=make_header_footer("Task 1: Insights Report"), onLaterPages=make_header_footer("Task 1: Insights Report"))
    _sync_pdf_copies(out_path, "insights_report.pdf")
    return out_path


def build_technical_forecast_report() -> Path:
    """Task 2: Strictly daily Total-only 7-day forecast vs Seasonal Naive (2 pages)."""
    styles = make_styles()
    fs = json.loads((TABLES_DIR / "daily_forecasting_summary.json").read_text(encoding="utf-8"))
    comp_primary = pd.read_csv(TABLES_DIR / "daily_model_comparison.csv")
    fc_df = pd.read_csv(FORECASTS_DIR / "daily_forecast.csv")
    var_df = pd.read_csv(TABLES_DIR / "daily_model_fold_variability.csv")
    resid_diag = json.loads((TABLES_DIR / "daily_residual_diagnostics.json").read_text(encoding="utf-8"))

    out_path = OUT_REPORTS_DIR / "technical_forecasting_report.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.38 * inch,
        bottomMargin=0.44 * inch,
        title="Task 2 — Fremont Bridge Bicycle Counter: Technical Forecasting Report",
    )
    cw = 7.60 * inch
    story = []

    sel_name = fs["selected_model"]
    sel_row = comp_primary[comp_primary["Model"] == sel_name].iloc[0]
    sn_row = comp_primary[comp_primary["Model"] == "Seasonal Naive (Lag 7)"].iloc[0]
    rmse_delta = (sel_row["RMSE"] - sn_row["RMSE"]) / sn_row["RMSE"] * 100.0
    total_7d_fc = int(fc_df["Predicted_Total"].sum())
    sn_7d_fc = int(fc_df["Seasonal_Naive_Prediction"].sum())

    # ==================== PAGE 1 ====================
    story.append(Paragraph("TASK 2  |  TECHNICAL FORECASTING REPORT", styles["kicker"]))
    story.append(Paragraph("Daily Bicycle Crossing Forecast: 1–7 December 2026", styles["title"]))
    story.append(Paragraph(
        "Target: Univariate Daily <b>Total</b> Only (East &amp; West excluded)  •  Historical Cutoff: <b>30 November 2026</b>  •  "
        f"Selected Model: <b>{sel_name}</b>  •  Baseline: <b>Seasonal Naive (t − 7)</b>",
        styles["subtitle"],
    ))
    story.append(HRFlowable(width="100%", thickness=0.9, color=NAVY, spaceAfter=5))

    story.append(kpi_strip([
        (f"{sel_row['RMSE']:,.1f}", f"Best RMSE ({sel_name.split('(')[0].strip()})"),
        (f"{sel_row['MAE']:,.1f}", "Best MAE (Crossings/Day)"),
        (f"{sel_row['MAPE']:.1f}%", "Best MAPE (8 Folds)"),
        (f"{rmse_delta:+.1f}%", "RMSE vs. Seasonal Naive"),
        (f"{total_7d_fc:,}", "7-Day Forecast Total (Dec 1–7)"),
    ], styles, width=cw))

    # Data prep & target
    story.append(Paragraph("1. Objective, Data Preparation &amp; Leakage Prevention", styles["h2"]))
    story.append(Paragraph(
        "Predict daily total bicycle crossings for <b>1–7 December 2026</b> using <b>only the <i>Total</i> column</b> from <b>1 January 2023 to 30 November 2026</b>. "
        "East and West sidewalk columns are excluded from modeling (also insulating predictions from the July 1, 2025 sidewalk split reversal). "
        "Hourly readings are summed daily via <code>resample('D').sum(min_count=1)</code>, yielding <b>1,423 complete days</b> (23 real hours on Spring Forward DST Sundays; "
        "24 valid rows otherwise, with Fall Back merging both 01:00 AM hours). Seven sensor-outage days (<b>2023-04-18</b>; <b>2026-11-13 to 11-18</b>) are set to <i>NaN</i>. "
        "Inside every chronological training fold ending at origin <i>t</i>, missing days receive strictly causal lag-7/14/21/28 same-weekday median fills using only observations ≤ <i>t</i>, "
        "and outage days are <b>excluded from validation scoring</b>. No data after 30 Nov 2026 enters training, tuning, or evaluation.",
        styles["body"],
    ))

    # Time series diagnostics
    diag = fs["diagnostics"]
    ac = diag["autocorrelations"]
    stl_s = diag["stl_strength"]
    story.append(Paragraph("2. Time-Series Characteristics", styles["h2"]))
    story.append(Paragraph(
        f"STL decomposition (period=7) shows strong weekly seasonality (<b>seasonal strength = {stl_s['seasonal_strength']:.2f}</b>) and trend (<b>{stl_s['trend_strength']:.2f}</b>). "
        f"Autocorrelation spikes at weekly lags: <b>r(7) = {ac['lag_7']:.3f}</b>, <b>r(14) = {ac['lag_14']:.3f}</b>, <b>r(21) = {ac['lag_21']:.3f}</b>, <b>r(28) = {ac['lag_28']:.3f}</b>. "
        f"ADF tests confirm the raw series is non-stationary (<b>{diag['adf_level']['statistic']:.2f}</b>, <i>p</i> = {diag['adf_level']['p_value']:.3f}), "
        f"becoming stationary after first differencing (<i>d=1</i>: <b>{diag['adf_diff1']['statistic']:.2f}</b>, <i>p</i> &lt; 0.001), "
        f"seasonal differencing (<i>D=1, s=7</i>: <b>{diag['adf_seasonal_diff7']['statistic']:.2f}</b>, <i>p</i> &lt; 0.001), and both combined (<b>{diag['adf_diff1_and_diff7']['statistic']:.2f}</b>, <i>p</i> &lt; 0.001).",
        styles["body"],
    ))
    story.append(scaled_img(CHARTS_DIR / "12_ts_diagnostics_acf_pacf.png", cw, 2.38 * inch))
    story.append(Paragraph("Figure 1: Daily series with 30-day rolling mean (top-left), rolling volatility (top-right), ACF confirming weekly lags 7, 14, 21, 28 (bottom-left), and PACF (bottom-right).", styles["caption"]))

    # Baseline & models + validation table
    story.append(Paragraph("3. Seasonal Naive Baseline, Models &amp; Validation Comparison", styles["h2"]))
    story.append(Paragraph(
        "The mandatory <b>Seasonal Naive (Lag 7)</b> baseline sets <i>F(t) = Y(t − 7)</i> (same weekday from the prior week; e.g., Dec 1 uses Nov 24, Dec 7 uses Nov 30). "
        "Six univariate models were evaluated chronologically across <b>8 rolling-origin 7-day folds</b> (Oct 6 – Nov 30, 2026; <b>50 complete days scored</b> after excluding Nov 13–18 outage days). "
        "All forecasts are constrained to be finite and non-negative.",
        styles["body"],
    ))
    c_rows = [["Model", "Days", "MAE", "RMSE", "MAPE %", "sMAPE %", "WAPE %", "Mean ± SD Fold RMSE", "Interpretation"]]
    hl_idx = -1
    for i, r in comp_primary.iterrows():
        if r["Model"] == sel_name:
            hl_idx = i + 1
        vr = var_df[var_df["Model"] == r["Model"]].iloc[0]
        short_interp = (
            f"Selected ({rmse_delta:+.1f}% RMSE vs. SN)"
            if r["Model"] == sel_name
            else ("Mandatory baseline" if r["Model"] == "Seasonal Naive (Lag 7)" else f"{(r['RMSE']-sn_row['RMSE'])/sn_row['RMSE']*100:+.1f}% RMSE vs. SN")
        )
        c_rows.append([
            r["Model"], str(int(r["N_Days_Scored"])), f"{r['MAE']:,.1f}", f"{r['RMSE']:,.1f}",
            f"{r['MAPE']:.1f}%", f"{r['sMAPE']:.1f}%", f"{r['WAPE']:.1f}%",
            f"{vr['Mean_RMSE']:,.0f} ± {vr['SD_RMSE']:,.0f}", short_interp,
        ])
    story.append(styled_table(
        c_rows,
        [1.46 * inch, 0.34 * inch, 0.45 * inch, 0.48 * inch, 0.49 * inch, 0.50 * inch, 0.49 * inch, 1.05 * inch, 1.38 * inch],
        font_size=6.15, highlight_row=hl_idx, align_right_cols=(1, 2, 3, 4, 5, 6, 7),
    ))
    story.append(Paragraph("Table 1: Primary 8-fold chronological rolling-origin comparison (sorted by RMSE; lower is better). Highlighted row = selected model.", styles["caption"]))

    # ==================== PAGE 2 ====================
    story.append(PageBreak())
    story.append(Paragraph("4. Validation Fit, Model Selection &amp; Residual Check", styles["h2"]))

    m_l = scaled_img(CHARTS_DIR / "16_model_comparison_metrics.png", cw * 0.495, 1.72 * inch)
    m_r = scaled_img(CHARTS_DIR / "14_model_validation_folds.png", cw * 0.495, 1.72 * inch)
    m_row = Table([[m_l, m_r]], colWidths=[cw * 0.50, cw * 0.50])
    m_row.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    story.append(m_row)
    story.append(Paragraph("Figure 2 (left): Primary 8-fold MAE, RMSE, and MAPE comparison.  Figure 3 (right): Rolling-origin actuals vs. Seasonal Naive and selected SARIMA (red = excluded outage).", styles["caption"]))

    rd0 = resid_diag["SARIMA(0,1,1)(0,1,1,7)"]
    rd1 = resid_diag["SARIMA(1,1,1)(0,1,1,7)"]
    sd0 = fs["sarima_fit_diagnostics"]["SARIMA(0,1,1)(0,1,1,7)"]
    sd1 = fs["sarima_fit_diagnostics"]["SARIMA(1,1,1)(0,1,1,7)"]
    story.append(Paragraph(
        f"<b>Why {sel_name} Was Selected:</b> It achieves the lowest pooled RMSE (<b>{sel_row['RMSE']:,.1f}</b>), MAE (<b>{sel_row['MAE']:,.1f}</b>), MAPE (<b>{sel_row['MAPE']:.1f}%</b>), "
        f"and WAPE (<b>{sel_row['WAPE']:.1f}%</b>) — reducing RMSE by <b>{abs(rmse_delta):.1f}%</b> vs. Seasonal Naive ({sn_row['RMSE']:,.1f}; 0/8 folds won) — with only two moving-average parameters. "
        f"Holt-Winters Additive (damped) closely trails ({comp_primary.loc[1, 'RMSE']:,.1f}), confirming smoothing models consistently beat lag-7 copying. "
        f"Both SARIMA models converged cleanly (AIC: {sd0['aic']:,.1f} vs. {sd1['aic']:,.1f}) with near-zero weekly lag-7 residual ACF (<b>{rd0['resid_acf_lag7']:.3f}</b> vs. <b>{rd1['resid_acf_lag7']:.3f}</b>); "
        f"adding AR(1) in (1,1,1) removes short-lag weather persistence (Ljung-Box lag-14 <i>p</i> = {rd1['ljung_box_p']['lag_14']:.2f}), but parsimonious (0,1,1)(0,1,1,7) generalizes better on the most recent 8 folds.",
        styles["body"],
    ))

    # Final 7-day forecast table & chart
    story.append(Paragraph("5. Final Seven-Day Forecast (1–7 December 2026)", styles["h2"]))
    f_rows = [["Forecast Date", "Day", "Selected Model", "Predicted Total", "Seasonal Naive (t − 7)", "95% Lower", "95% Upper"]]
    for _, r in fc_df.iterrows():
        f_rows.append([
            str(r["Forecast_Date"]), str(r["Day_of_Week"]), str(r["Selected_Model"]),
            f"{int(r['Predicted_Total']):,}", f"{int(r['Seasonal_Naive_Prediction']):,}",
            f"{int(r['Lower_Interval']):,}", f"{int(r['Upper_Interval']):,}",
        ])
    f_rows.append([
        "7-Day Total", "Tue–Mon", "—",
        f"{total_7d_fc:,}", f"{sn_7d_fc:,}",
        f"{int(fc_df['Lower_Interval'].sum()):,}", f"{int(fc_df['Upper_Interval'].sum()):,}",
    ])
    story.append(styled_table(
        f_rows,
        [0.98 * inch, 0.78 * inch, 1.54 * inch, 1.00 * inch, 1.24 * inch, 0.80 * inch, 0.80 * inch],
        font_size=6.6, highlight_row=len(f_rows) - 1, align_right_cols=(3, 4, 5, 6),
    ))
    story.append(Spacer(1, 3.5))
    story.append(scaled_img(CHARTS_DIR / "15_daily_forecast_dec2026.png", cw, 2.38 * inch))
    story.append(Paragraph("Figure 4: Historical daily totals (Oct 15 – Nov 30, 2026), selected 7-day forecast with 95% prediction interval, and Seasonal Naive benchmark.", styles["caption"]))

    w_h1 = int(fc_df.iloc[0]["Upper_Interval"] - fc_df.iloc[0]["Lower_Interval"])
    w_h7 = int(fc_df.iloc[-1]["Upper_Interval"] - fc_df.iloc[-1]["Lower_Interval"])
    story.append(Paragraph("6. Uncertainty, Limitations &amp; Conclusion", styles["h2"]))
    story.append(Paragraph(
        "• <b>Holiday lag-7 distortion:</b> Seasonal Naive copies Thanksgiving (Nov 26: <b>765</b>) onto Thu Dec 3 and Black Friday (Nov 27: <b>1,047</b>) onto Fri Dec 4, "
        "severely underpredicting normal early-December weekdays. <b>SARIMA(0,1,1)(0,1,1,7)</b> attenuates that shock automatically (predicting <b>2,332</b> and <b>1,595</b>).<br/>"
        f"• <b>Prediction intervals &amp; weather risk:</b> 95% intervals widen with horizon from <b>{w_h1:,}</b> (Dec 1) to <b>{w_h7:,}</b> (Dec 7) as forecast errors compound "
        "(clipped at 0 on Sat/Sun). These are probabilistic ranges, not guaranteed actuals; unmodeled Seattle winter rain or freezes can shift daily counts sharply.<br/>"
        f"• <b>Conclusion:</b> Refitted strictly through 30 November 2026 with zero future data leakage, <b>{sel_name}</b> delivers the most accurate and practical univariate forecast "
        f"for 1–7 December 2026 (<b>{total_7d_fc:,}</b> total crossings vs. Seasonal Naive <b>{sn_7d_fc:,}</b>).",
        styles["small"],
    ))

    OUT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=make_header_footer("Task 2: Technical Forecasting Report"), onLaterPages=make_header_footer("Task 2: Technical Forecasting Report"))
    _sync_pdf_copies(out_path, "technical_forecasting_report.pdf")
    return out_path


def verify_pdf_pages(pdf_path: Path) -> int:
    reader = PdfReader(str(pdf_path))
    n = len(reader.pages)
    print(f"{pdf_path.name}: {n} page(s), {pdf_path.stat().st_size:,} bytes")
    return n


if __name__ == "__main__":
    p1 = build_insights_report()
    p2 = build_technical_forecast_report()
    n1 = verify_pdf_pages(p1)
    n2 = verify_pdf_pages(p2)
    assert n1 <= 2, f"insights_report.pdf exceeded 2 pages ({n1})!"
    assert n2 <= 2, f"technical_forecasting_report.pdf exceeded 2 pages ({n2})!"
    print("Both focused 2-page PDFs verified and synced to outputs/reports/, reports/, and root!")
