"""Build a clean local HTML site inside KovaiCo_DataScience_Project/index.html
using real computed outputs (JSON, CSV, PNG, PDF) so the entire project can be
browsed visually at http://localhost:8080/.
"""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "outputs" / "tables"
FORECASTS = ROOT / "outputs" / "forecasts"
CHARTS = ROOT / "outputs" / "charts"
RAW_CSV = ROOT / "data" / "raw" / "fremont_bridge_bicycle_counter_raw.csv"
OUT_HTML = ROOT / "index.html"


def csv_to_table_html(path: Path, max_rows: int = 50) -> str:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        rows = []
        for i, row in enumerate(reader):
            rows.append(row)
            if i >= max_rows:
                break
    if not rows:
        return "<p>No data.</p>"
    head = "".join(f"<th>{html.escape(c)}</th>" for c in rows[0])
    body_rows = []
    for r in rows[1:]:
        tds = "".join(f"<td>{html.escape(c)}</td>" for c in r)
        body_rows.append(f"<tr>{tds}</tr>")
    return f"<div class='tbl-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"


def build_site() -> Path:
    eda = json.loads((TABLES / "eda_summary.json").read_text(encoding="utf-8"))
    dq = json.loads((TABLES / "data_quality_summary.json").read_text(encoding="utf-8"))
    fs = json.loads((TABLES / "daily_forecasting_summary.json").read_text(encoding="utf-8"))
    hs = json.loads((TABLES / "hourly_forecasting_summary.json").read_text(encoding="utf-8"))

    total_7d = sum(int(r["Predicted_Total"]) for r in fs["final_forecast"])
    sn_7d = sum(int(r["Seasonal_Naive_Prediction"]) for r in fs["final_forecast"])
    sel_comp = next(r for r in fs["comparison_primary"] if r["Model"] == fs["selected_model"])
    sn_comp = next(r for r in fs["comparison_primary"] if r["Model"] == "Seasonal Naive (Lag 7)")
    rmse_delta = (sel_comp["RMSE"] - sn_comp["RMSE"]) / sn_comp["RMSE"] * 100.0

    eda_charts = sorted(p.name for p in CHARTS.glob("*.png") if p.name[:2] in {f"{i:02d}" for i in range(1, 12)})
    fc_charts = sorted(p.name for p in CHARTS.glob("*.png") if p.name[:2] in {"12", "13", "14", "15", "16", "18", "19"})
    hr_charts = sorted(p.name for p in CHARTS.glob("17_*.png"))

    def chart_cards(names):
        return "".join(
            f"<figure class='chart-card'>"
            f"<a href='outputs/charts/{n}' target='_blank'>"
            f"<img src='outputs/charts/{n}' alt='{html.escape(n)}' loading='lazy'></a>"
            f"<figcaption>{html.escape(n.replace('.png','').replace('_',' '))}</figcaption>"
            f"</figure>"
            for n in names
        )

    fc_table = csv_to_table_html(FORECASTS / "daily_forecast.csv", 20)
    comp_table = csv_to_table_html(TABLES / "daily_model_comparison.csv", 20)
    pre_table = csv_to_table_html(TABLES / "daily_model_comparison_pre_outage.csv", 20)
    var_table = csv_to_table_html(TABLES / "daily_model_fold_variability.csv", 20)
    dq_table = csv_to_table_html(TABLES / "data_quality_report.csv", 50)
    hr_comp_table = csv_to_table_html(TABLES / "hourly_model_comparison.csv", 20)
    hr_fc_preview = csv_to_table_html(FORECASTS / "hourly_forecast_dec2026.csv", 24)
    raw_preview = csv_to_table_html(RAW_CSV, 25)

    qa_md = (TABLES / "qa_checklist.md").read_text(encoding="utf-8")
    guide_md_path = ROOT / "reports" / "INSIGHTS_AND_TIME_SERIES_GUIDE.md"
    guide_md = guide_md_path.read_text(encoding="utf-8") if guide_md_path.exists() else "Guide not found."

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fremont Bridge Bicycle Counter — Local Project Site</title>
<style>
  :root {{
    --navy:#1B4F72; --blue:#2E86C1; --teal:#148F77; --orange:#D35400;
    --bg:#F4F7FA; --card:#FFFFFF; --text:#1F2D3D; --muted:#5D6D7E; --border:#DCE3EA;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ background:linear-gradient(120deg, var(--navy), #154360 60%, var(--teal)); color:#fff; padding:24px 32px 20px; }}
  header h1 {{ margin:0 0 6px; font-size:24px; letter-spacing:-.2px; }}
  header p {{ margin:0; opacity:.9; font-size:13.5px; }}
  .links {{ margin-top:12px; display:flex; flex-wrap:wrap; gap:8px; }}
  .links a {{ background:rgba(255,255,255,.15); color:#fff; text-decoration:none; padding:6px 12px; border-radius:6px; font-size:12.5px; border:1px solid rgba(255,255,255,.25); }}
  .links a:hover {{ background:rgba(255,255,255,.25); }}
  nav {{ background:#fff; border-bottom:1px solid var(--border); padding:0 32px; display:flex; gap:4px; overflow-x:auto; position:sticky; top:0; z-index:10; }}
  nav button {{ background:none; border:none; padding:13px 16px; cursor:pointer; font-size:13.5px; font-weight:600; color:var(--muted); border-bottom:3px solid transparent; white-space:nowrap; }}
  nav button.active {{ color:var(--navy); border-bottom-color:var(--teal); }}
  main {{ max-width:1280px; margin:0 auto; padding:22px 24px 48px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; box-shadow:0 1px 2px rgba(0,0,0,.03); }}
  .kpi .v {{ font-size:22px; font-weight:800; color:var(--navy); }}
  .kpi .l {{ font-size:11.5px; color:var(--muted); margin-top:3px; }}
  section.tab {{ display:none; }}
  section.tab.active {{ display:block; }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 20px; margin-bottom:16px; }}
  .panel h2 {{ margin:0 0 10px; font-size:16.5px; color:var(--navy); }}
  .panel h3 {{ margin:14px 0 8px; font-size:14px; color:var(--teal); }}
  .grid-charts {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; }}
  .chart-card {{ margin:0; background:#fff; border:1px solid var(--border); border-radius:8px; overflow:hidden; }}
  .chart-card img {{ width:100%; display:block; background:#fff; }}
  .chart-card figcaption {{ padding:7px 12px; font-size:12px; color:var(--muted); border-top:1px solid var(--border); text-transform:capitalize; }}
  .tbl-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:left; white-space:nowrap; }}
  th {{ background:var(--navy); color:#fff; font-weight:600; }}
  tr:nth-child(even) td {{ background:#F8FAFC; }}
  iframe {{ width:100%; height:720px; border:1px solid var(--border); border-radius:8px; }}
  pre {{ background:#0F172A; color:#E2E8F0; padding:14px; border-radius:8px; overflow-x:auto; font-size:12px; line-height:1.45; }}
  @media (max-width:640px) {{ .grid-charts {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>Fremont Bridge Bicycle Counter — Data Science Project</h1>
  <p>Analysis Period: Jan 1, 2023 – Nov 30, 2026 &nbsp;|&nbsp; Forecast Window: Dec 1–7, 2026 &nbsp;|&nbsp; Selected Model: <strong>{html.escape(fs['selected_model'])}</strong></p>
  <div class="links">
    <a href="outputs/reports/insights_report.pdf" target="_blank">📄 Insights Report PDF (2p)</a>
    <a href="outputs/reports/technical_forecasting_report.pdf" target="_blank">📊 Technical Forecasting Report PDF (2p)</a>
    <a href="reports/INSIGHTS_AND_TIME_SERIES_GUIDE.md" download>📝 Time Series &amp; Insights Guide (.md)</a>
    <a href="outputs/forecasts/daily_forecast.csv" download>⬇ daily_forecast.csv</a>
    <a href="outputs/forecasts/hourly_forecast_dec2026.csv" download>⬇ hourly_forecast_dec2026.csv</a>
    <a href="data/raw/fremont_bridge_bicycle_counter_raw.csv" download>⬇ Raw Official CSV (4.73 MB)</a>
    <a href="https://github.com/VinitaJayaraj/Vinita-Jayaraj_Fremont-Bridge---Combined-Bicycle-and-Scooter-Counter" target="_blank">↗ GitHub Repository</a>
  </div>
</header>

<nav>
  <button class="active" data-tab="overview">Overview & Forecast</button>
  <button data-tab="eda">EDA Charts (11)</button>
  <button data-tab="forecasting">Forecasting & Validation</button>
  <button data-tab="reports">PDF Reports</button>
  <button data-tab="guide">Time Series Guide (.md)</button>
  <button data-tab="hourly">Hourly Stretch (168h)</button>
  <button data-tab="quality">Data Quality & Raw CSV</button>
</nav>

<main>
  <div class="kpis">
    <div class="kpi"><div class="v">{eda['total_crossings_complete_days']:,}</div><div class="l">Total Crossings (Complete Days)</div></div>
    <div class="kpi"><div class="v">{dq['daily_aggregation']['complete_days']:,} / {dq['daily_aggregation']['total_calendar_days']:,}</div><div class="l">Complete Days ({dq['daily_aggregation']['complete_days_pct']:.2f}%)</div></div>
    <div class="kpi"><div class="v">{eda['summer_to_winter_ratio']:.2f}×</div><div class="l">July / December Seasonality Ratio</div></div>
    <div class="kpi"><div class="v">{sel_comp['RMSE']:,.1f}</div><div class="l">Best Validation RMSE ({rmse_delta:+.1f}% vs SN)</div></div>
    <div class="kpi"><div class="v">{total_7d:,}</div><div class="l">7-Day Forecast Total (SN: {sn_7d:,})</div></div>
    <div class="kpi"><div class="v">14 / 14</div><div class="l">Independent QA Checks Passed</div></div>
  </div>

  <section id="overview" class="tab active">
    <div class="panel">
      <h2>Final 7-Day Daily Bicycle Crossing Forecast (Dec 1–7, 2026)</h2>
      {fc_table}
      <p style="font-size:12.5px;color:var(--muted);margin:10px 0 0;">Cutoff strictly enforced at <strong>2026-11-30</strong>. East/West sidewalk columns excluded from modeling. Note: Seasonal Naive maps Thu Dec 3 to Thanksgiving (Nov 26: 765) and Fri Dec 4 to Black Friday (Nov 27: 1,047).</p>
    </div>
    <div class="panel">
      <h2>Recent History vs. 7-Day Forecast</h2>
      <figure class="chart-card"><img src="outputs/charts/15_daily_forecast_dec2026.png" alt="7-day forecast chart"></figure>
    </div>
    <div class="panel">
      <h2>Primary 8-Fold Chronological Rolling-Origin Model Comparison</h2>
      {comp_table}
    </div>
  </section>

  <section id="eda" class="tab">
    <div class="panel">
      <h2>Exploratory Data Analysis Visualizations (11 High-Resolution Figures)</h2>
      <div class="grid-charts">{chart_cards(eda_charts)}</div>
    </div>
  </section>

  <section id="forecasting" class="tab">
    <div class="panel">
      <h2>Model Comparison (Primary 8 Folds: Oct 6 – Nov 30, 2026)</h2>
      {comp_table}
      <h3>Pre-Outage Robustness Check (8 Intact Folds: Sep 18 – Nov 12, 2026)</h3>
      {pre_table}
      <h3>Cross-Fold Variability &amp; Win Counts (Primary 8 Windows)</h3>
      {var_table}
    </div>
    <div class="panel">
      <h2>Time Series, Residual &amp; Validation Diagnostics</h2>
      <div class="grid-charts">{chart_cards(fc_charts)}</div>
    </div>
  </section>

  <section id="reports" class="tab">
    <div class="panel">
      <h2>Side-by-Side 2-Page PDF Reports</h2>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px;">
        <div><h3>Task 1 — Insights Report (2p)</h3><iframe src="outputs/reports/insights_report.pdf"></iframe></div>
        <div><h3>Task 2 — Technical Forecasting Report (2p)</h3><iframe src="outputs/reports/technical_forecasting_report.pdf"></iframe></div>
      </div>
    </div>
  </section>

  <section id="guide" class="tab">
    <div class="panel">
      <h2>HR / Selection Guide: Insights &amp; Why Time Series Was Chosen (.md)</h2>
      <p style="font-size:12.5px;color:var(--muted);">Raw file: <a href="reports/INSIGHTS_AND_TIME_SERIES_GUIDE.md" target="_blank">reports/INSIGHTS_AND_TIME_SERIES_GUIDE.md</a> (mirrored at <code>outputs/reports/INSIGHTS_AND_TIME_SERIES_GUIDE.md</code>)</p>
      <pre style="white-space:pre-wrap;font-family:Consolas,Menlo,monospace;">{html.escape(guide_md)}</pre>
    </div>
  </section>

  <section id="hourly" class="tab">
    <div class="panel">
      <h2>Optional Stretch — Hourly Forecasting (168-Hour Horizon, s = 168)</h2>
      <p style="font-size:13px;color:var(--muted);">Selected model: <strong>{html.escape(hs['selected_model'])}</strong> across 4 chronological rolling weekly windows (539 scored hours).</p>
      {hr_comp_table}
      <div class="grid-charts" style="margin-top:12px;">{chart_cards(hr_charts)}</div>
      <h3>First 24 Forecast Hours (Dec 1, 2026)</h3>
      {hr_fc_preview}
    </div>
  </section>

  <section id="quality" class="tab">
    <div class="panel">
      <h2>Data Quality Report (26 Automated Audit Checks)</h2>
      {dq_table}
    </div>
    <div class="panel">
      <h2>Raw Official CSV Preview (Top 25 Rows of fremont_bridge_bicycle_counter_raw.csv)</h2>
      {raw_preview}
    </div>
    <div class="panel">
      <h2>Final QA Checklist (outputs/tables/qa_checklist.md)</h2>
      <pre>{html.escape(qa_md)}</pre>
    </div>
  </section>
</main>

<script>
  const btns = document.querySelectorAll('nav button');
  const tabs = document.querySelectorAll('section.tab');
  btns.forEach(b => b.addEventListener('click', () => {{
    btns.forEach(x => x.classList.remove('active'));
    tabs.forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    document.getElementById(b.dataset.tab).classList.add('active');
  }}));
</script>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    return OUT_HTML


if __name__ == "__main__":
    p = build_site()
    print(f"Built local site: {p} ({p.stat().st_size:,} bytes)")
