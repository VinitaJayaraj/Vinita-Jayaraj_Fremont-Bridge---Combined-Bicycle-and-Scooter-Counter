# Fremont Bridge Bicycle Counter — Insights & Time Series Forecasting Guide

> **Format:** HR / Hiring-Panel Ready Summary (Markdown)  
> **Source Dataset:** City of Seattle Open Data Portal — Fremont Bridge Combined Bicycle and Scooter Counter (`65db-xm6k`)  
> **Historical Period:** `1 January 2023` – `30 November 2026` (inclusive, Seattle Local Time)  
> **Forecast Horizon:** `1 December 2026` – `7 December 2026` (univariate daily `Total` only; optional 168-hour stretch)  
> **Companion PDFs:** [insights_report.pdf](insights_report.pdf) (2 pages) · [technical_forecasting_report.pdf](technical_forecasting_report.pdf) (2 pages)

---

## 1. Executive Summary

- **4,045,883 total bicycle crossings** across **1,423 complete days** out of 1,430 (`99.51%` completeness).
- **Strong multi-year growth:** Equivalent Jan–Nov average daily ridership rose **+39.0%** from `2023` (**2,589.8/day**) to `2026` (**3,600.8/day**).
- **Sharp seasonality & commuting structure:** **July (`4,062.1/day`)** is **2.89×** busier than **December (`1,407.9/day`)**; weekdays average **3,160.3/day** vs. weekends **2,051.7/day** (**+54.0%**, *p* < 10⁻⁵⁶).
- **Forecasting result:** **`SARIMA(0,1,1)(0,1,1,7)`** achieved the lowest primary 8-fold rolling-origin error (**RMSE `740.78`**, **MAE `524.56`**, **MAPE `28.64%`**, **WAPE `17.21%`**), outperforming the mandatory **`Seasonal Naive (Lag 7)`** baseline (**RMSE `967.06`**, **MAE `687.35`**) by **−23.4% RMSE**.
- **7-day forecast (`Dec 1–7, 2026`):** **`12,601` total crossings** (vs. Seasonal Naive `10,772`, which erroneously copies Thanksgiving `765` and Black Friday `1,047` onto normal early-December weekdays).

---

## 2. Data Quality, DST & Missing-Value Treatment (and Why)

Raw CSV: **124,139 rows × 4 columns** (`2012-10-02 13:00` to `2026-11-30 23:00`), preserved unmodified in `data/raw/`. Four pre-2023 peak hours contain comma formatting (`1,004`–`1,097`), parsed explicitly with `thousands=","`.

Within `2023-01-01` to `2026-11-30` (**34,320 hourly rows**, **1,430 calendar days**):
- **0** duplicate rows, **0** duplicate timestamps, **0** missing hourly slots, **0** negatives, **0** `Total != West + East` mismatches.

| Anomaly Type | Count | Exact Dates / Hours | Treatment | Why This Matters |
|---|---:|---|---|---|
| **Spring Forward DST (`02:00 AM`)** | 4 rows (`NaN`) | Mar 12 ’23; Mar 10 ’24; Mar 9 ’25; Mar 8 ’26 | Kept as non-existent local clock hour; day counted as **23/23 complete** | Imputing `02:00 AM` would invent a physical hour that never occurred in `America/Los_Angeles`. |
| **Fall Back DST (`01:00 AM`)** | 4 rows | Nov 5 ’23; Nov 3 ’24; Nov 2 ’25; Nov 1 ’26 | Flagged and kept intact | Counter combines both repeated `01:00 AM` hours into one row (e.g., `120` on Nov 1 ’26 vs. `19`–`35` on adjacent Sundays). |
| **`NaN` Sensor Outage** | 11 rows (`NaN`) | `2023-04-18` `00:00`–`10:00` | Daily `Total` set to `NaN` (incomplete) | Missing morning commute peak makes raw sum (`1,215`) artificially low vs. normal Tuesdays (`3,087`–`3,932`). |
| **Zero-Logged Sensor Outage** | 133 rows (`0`) | `2026-11-13 00:00` – `2026-11-18 12:00` | Reclassified to `NaN`; days set to `NaN` | Includes **76 daytime zero hours** vs. **0** daytime zeros (`06:00`–`22:00`) anywhere else in 2023–2026. Leaving them as `0` would wreck averages, Seasonal Naive lag-7, and MAPE. |
| **Genuine Overnight Zeros** | 352 rows (`0`) | Strictly `23:00`–`05:00` across 2023–2026 | **Preserved unchanged** | True low overnight traffic, not missingness. |

**Training vs. Evaluation Rule:** For models needing an uninterrupted daily grid (`freq="D"`), those **7 outage days** receive a **strictly causal preceding 4-week same-weekday median fill** *inside each training fold only*. They are **never** treated as observed actuals in EDA summaries or validation error metrics.

---

## 3. Key Exploratory Data Analysis (EDA) Insights

1. **Accelerating Growth (+39.0% Jan–Nov, 2023 → 2026):** Using equivalent Jan–Nov windows (avoiding partial-year bias against 2026), daily averages climbed:
   - `2023`: **2,589.8/day** (`862,408` / 333 complete days)
   - `2024`: **2,656.7/day** (**+2.6% YoY**)
   - `2025`: **2,938.6/day** (**+10.6% YoY**)
   - `2026`: **3,600.8/day** (**+22.5% YoY**)
2. **Annual Seasonality (2.89× Swing):** July peaks at **4,062.1/day** while December troughs at **1,407.9/day**; variability also rises in summer (daily IQR = `1,946`, SD = `1,309.3`).
3. **Commuter-Driven Weekday Dominance:** Weekdays average **3,160.3/day** vs. weekends **2,051.7/day** (**1.54×** ratio; Welch’s `t = 17.13`, `p = 2.34e-57`; Mann-Whitney `p = 5.62e-46`). **Tuesday (`3,514.8/day`)** is busiest; **Sunday (`1,920.5/day`)** is quietest.
4. **Bimodal Weekday vs. Unimodal Weekend Hourly Profiles:** Weekdays peak sharply at **08:00 AM (`370.6/hr`)** and **05:00 PM (`420.8/hr`)**; weekends peak gently at **02:00 PM (`190.2/hr`)**. High hourly outliers (max **`951/hr`** on `2026-05-28 17:00`) are real commute surges and are preserved.
5. **Real Extreme Days vs. Sensor Errors:** Only **1** complete day crosses the upper IQR fence (`6,686.5`): `2026-07-06` (**`6,755`**, `z = +2.99`; zero days have `|z| > 3`). Lowest valid days are real holidays/winter disruptions (Christmas 2023: `105`; Christmas 2024: `140`; Jan 13, 2024: `232`; Christmas 2025: `375`).
6. **Abrupt Sidewalk Split Reversal (`2025-07-01 00:00`):** At 5:00 PM, East sidewalk share jumped overnight from **31.2%** (pre-July 2025) to **74.1%** (post-July 2025), mirroring West. Because `Total = West + East` stays continuous with zero mismatches, **forecasting `Total` exclusively** completely isolates predictions from this structural break.

---

## 4. Why Time Series Forecasting Was Chosen & Important Concepts

This is the **core methodological reason** the problem must be solved as a **time series** rather than a standard tabular ML problem:

### A. Why Time Series (and Not Random Train/Test Split or Plain Regression)?
1. **Observations are NOT independent (strong autocorrelation):** Today’s bicycle count strongly depends on yesterday’s count (`r(1) = 0.768`) and even more strongly on the same weekday in prior weeks (`r(7) = 0.758`, `r(14) = 0.746`, `r(21) = 0.726`, `r(28) = 0.697`).
2. **Temporal order & zero data leakage:** Randomly shuffling dates into train/test splits would let a model “peek” at Tuesday Nov 24 and Thursday Nov 26 to predict Wednesday Nov 25 — producing artificially optimistic accuracy that collapses in real deployment.
3. **Evolving level & seasonality:** Ridership jumped **+39.0%** from 2023 to 2026 and swings **2.89×** between winter and summer. Time series models naturally track shifting **level**, **trend**, and **seasonal cycles** without external features.
4. **Univariate constraint:** The task mandates using **only `Total`** (no East/West sidewalk predictors, and no external weather/holiday APIs). Statistical time series models are purpose-built for univariate sequential forecasting.

### B. Core Time Series Concepts Demonstrated in This Project

| Concept | Plain-English Meaning | Actual Evidence in This Project |
|---|---|---|
| **Decomposition (STL)** | Separates a series into **Trend + Seasonality + Residual**. | Weekly STL (`period=7`): **trend strength = `0.787`**, **seasonal strength = `0.581`**, residual SD = `529.7` (down from total SD `1,306.5`). |
| **Stationarity & ADF Test** | A stationary series has stable mean/variance over time; ARIMA needs stationarity via differencing. | **Raw level:** ADF = `-2.31`, `p = 0.168` (**non-stationary**). **First diff (`d=1`):** ADF = `-11.01`, `p = 6.4e-20`. **Seasonal diff (`D=1, s=7`):** ADF = `-9.47`, `p = 4.1e-16`. **Both (`d=1, D=1`):** ADF = `-14.63`, `p = 3.7e-27` (**strongly stationary**). |
| **ACF & PACF** | Measures how strongly today correlates with past lags (direct vs. indirect) to spot seasonality and choose `p, q, P, Q`. | ACF spikes cleanly at **lags 7, 14, 21, 28** (`0.758 → 0.697`), directly justifying seasonal period **`s = 7`**. |
| **Seasonal Naive Baseline** | Simplest credible benchmark: *“next Tuesday = this Tuesday”* (`F(t) = Y(t − 7)`). Every complex model must beat it to justify its complexity. | Actual `Nov 24–30` copied directly to `Dec 1–7` (`[2417, 1577, 765, 1047, 1987, 1202, 1777]`). Primary 8-fold **RMSE = `967.06`**, **MAE = `687.35`**. |
| **Exponential Smoothing (Holt-Winters)** | Updates level, optional damped trend, and weekly additive seasonality using decaying weights (recent observations matter more). | `Holt-Winters (Add, Damped)`: **RMSE = `741.13`**, **MAE = `534.42`** (**−23.4% RMSE vs. Seasonal Naive**). Nearly ties SARIMA! |
| **SARIMA `(p,d,q)(P,D,Q,s)`** | Combines differencing (`d, D`), autoregressive memory (`p, P`), and moving-average error smoothing (`q, Q`) at seasonal period `s=7`. | **`SARIMA(0,1,1)(0,1,1,7)`** (the classic weekly “airline” model): **RMSE = `740.78`**, **MAE = `524.56`**, **MAPE = `28.64%`**, **WAPE = `17.21%`**. |
| **Rolling-Origin Validation** | Simulates real weekly forecasting repeatedly across history: train on `≤ t`, forecast `t+1 … t+7`, step forward, score, repeat. | **8 consecutive weekly folds** (`Oct 6 – Nov 30, 2026`, 50 complete days scored) **+** **8 intact pre-outage folds** (`Sep 18 – Nov 12, 2026`, 56/56 days). |
| **Cross-Fold Variability** | Guards against picking a model that got lucky on *one* favorable week. | `SARIMA(0,1,1)(0,1,1,7)` Mean RMSE **`665.1 ± 336.4`** (median `557.6`; **`2/8` wins**) vs. `Seasonal Naive` **`891.2 ± 389.0`** (median `872.0`; **`0/8` wins**). |
| **Error Metrics (`MAE`, `RMSE`, `MAPE`, `sMAPE`, `WAPE`)** | `MAE` = typical miss in bicycles; `RMSE` = penalizes large misses harder; `MAPE` = % miss (sensitive to small actuals); `WAPE` = total-volume-weighted % error. | Reporting all 5 keeps evaluation honest — especially when holiday/winter days drop low (making `MAPE` inflate while `WAPE` stays stable at `17.2%`). |
| **Residual Diagnostics (Ljung-Box)** | Good forecasts leave behind unpredictable white noise (no leftover weekly pattern). | Weekly lag-7 residual ACF is near zero for both SARIMA models (`r_7 = -0.012` for `(0,1,1)`, `0.015` for `(1,1,1)`). Short-lag persistence remains in `(0,1,1)` (`p < 0.001`), whereas AR(1) in `(1,1,1)` achieves white noise (`Ljung-Box p = 0.95 / 0.80 / 0.64 / 0.52` at lags 7/14/21/28). |
| **Prediction Intervals & Horizon Uncertainty** | Quantifies forecast uncertainty as a range instead of false precision. Intervals widen with horizon `h` as errors compound. | Selected `SARIMA` 95% PI widens from **`2,540` bikes wide** on Dec 1 (`[1,241, 3,781]`) to **`3,281` bikes wide** on Dec 7 (`[286, 3,567]`). Lower bounds on Sat/Sun are clipped at `0`. |

### C. Why `SARIMA(0,1,1)(0,1,1,7)` Was Selected (Balanced Decision)
1. **Best primary out-of-sample accuracy across ALL metrics:** Lowest pooled RMSE (`740.78`), MAE (`524.56`), MAPE (`28.64%`), sMAPE (`20.01%`), and WAPE (`17.21%`) on the 8 latest rolling windows.
2. **Consistent cross-fold stability:** Lowest mean RMSE (`665.1`) and median RMSE (`557.6`) across the 8 folds — not a single-week fluke.
3. **Parsimony & generalizability:** With only 2 parameters (`ma.L1`, `ma.S.L7`), it avoids overfitting relative to `SARIMA(1,1,1)(0,1,1,7)` (which led on the intact pre-outage window at RMSE `663.56` and achieved white-noise residuals, making it a strong runner-up!).
4. **Practical holiday robustness:** Unlike `Seasonal Naive`, it **does not blindly copy Thanksgiving (`765`) onto Thu Dec 3 or Black Friday (`1,047`) onto Fri Dec 4** — predicting **`2,332`** and **`1,595`** instead!

---

## 5. Model Comparison & Final 7-Day Forecast (`2026-12-01` – `2026-12-07`)

### Primary 8-Fold Rolling-Origin Validation (`Oct 6 – Nov 30, 2026`; 50 Complete Days)

| Model | MAE | RMSE | MAPE (%) | sMAPE (%) | WAPE (%) | Mean ± SD Fold RMSE | Folds Won |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`SARIMA(0,1,1)(0,1,1,7)`** *(Selected)* | **524.56** | **740.78** | **28.64%** | **20.01%** | **17.21%** | **665.1 ± 336.4** | 2/8 |
| Holt-Winters (Add, Damped) | 534.42 | 741.13 | 28.93% | 20.37% | 17.54% | 669.2 ± 329.8 | 2/8 |
| Holt-Winters (Add, No Trend) | 534.91 | 741.64 | 28.96% | 20.39% | 17.55% | 669.5 ± 330.1 | 0/8 |
| `SARIMA(1,1,1)(0,1,1,7)` | 560.08 | 795.29 | 31.33% | 21.40% | 18.38% | 705.9 ± 359.7 | 2/8 |
| 4-Week Same-Weekday Mean | 669.78 | 902.22 | 34.97% | 23.78% | 21.98% | 824.6 ± 404.2 | 2/8 |
| Seasonal Naive (Lag 7) *(Baseline)* | 687.35 | 967.06 | 34.23% | 24.05% | 22.56% | 891.2 ± 389.0 | 0/8 |

### Final 7-Day Daily Forecast (`outputs/forecasts/daily_forecast.csv`)

| Date | Day | Selected Prediction | Seasonal Naive (`t−7`) | 95% Lower | 95% Upper | Note |
|---|---|---:|---:|---:|---:|---|
| 2026-12-01 | Tuesday | **2,511** | 2,417 | 1,241 | 3,781 | Normal winter Tuesday |
| 2026-12-02 | Wednesday | **2,433** | 1,577 | 1,094 | 3,772 | Smooths prior-week dip |
| 2026-12-03 | Thursday | **2,332** | 765 | 927 | 3,736 | Avoids Thanksgiving distortion |
| 2026-12-04 | Friday | **1,595** | 1,047 | 129 | 3,062 | Avoids Black Friday distortion |
| 2026-12-05 | Saturday | **1,059** | 1,987 | 0 | 2,586 | Lower bound clipped at 0 |
| 2026-12-06 | Sunday | **744** | 1,202 | 0 | 2,329 | Lower bound clipped at 0 |
| 2026-12-07 | Monday | **1,927** | 1,777 | 286 | 3,567 | Early-December Monday |
| **Total** | **Tue–Mon** | **12,601** | **10,772** | **3,677** | **22,833** | |

---

## 6. Optional Stretch: What Changed When Moving from Daily to Hourly Forecasting?

| Aspect | Daily Forecasting (Task 2) | Hourly Forecasting (Optional Stretch) | Why It Changed |
|---|---|---|---|
| **Forecast Horizon** | 7 steps (7 days) | **168 steps** (7 × 24 hours) | Hourly resolution multiplies horizon length by 24×. |
| **Seasonal Period (`s`)** | **`s = 7`** (weekly cycle) | **`s = 168`** (hour-of-week cycle) | Captures both diurnal rush-hour peaks (08:00/17:00) and weekday/weekend shift in one period. |
| **Candidate Models** | Seasonal Naive, 4W Mean, Holt-Winters, **SARIMA** | Seasonal Naive (Lag 168), 4W Same-Hour Mean, EWMA Profile, Holt-Winters (`s=168`) | Standard `SARIMAX` at `s=168` is computationally heavy and requires estimating long seasonal lags; simpler profile/smoothing methods are faster and avoid over-parameterization. |
| **Validation Windows** | **8** rolling 7-day folds (50 complete days) | **4** rolling 168-hour folds (539 scored hours) | Balances compute time while still testing across multiple recent weeks chronologically. |
| **Near-Zero `MAPE` Handling** | All daily actuals ≥ 105 (safe for standard `MAPE`) | **352** genuine overnight zero hours + many 1–5 counts → uses **`MAPE_gt1`**, `sMAPE`, and `WAPE` | Prevents division by zero and exploding % errors from overnight `0`–`1` crossings. |
| **DST Sensitivity** | Spring Forward = valid 23-hr day; Fall Back = 25-hr combined sum | Individual `02:00 AM` Spring Forward slot is `NaN`; `01:00 AM` Fall Back row spikes (~2×) | Hourly lag-168 indexes can hit DST boundaries directly if not flagged explicitly. |
| **Winning Model** | **`SARIMA(0,1,1)(0,1,1,7)`** (beats baseline by −23.4% RMSE) | **`Hourly Seasonal Naive (Lag 168)`** (MAE **38.74**, RMSE **69.26**, WAPE **37.16%**) | **`Holt-Winters (s=168)` scored RMSE `105.21` (worse than naive!)** because fitting 168 additive seasonal states on 10 trailing weeks overfits overnight/outlier noise — illustrating why simpler models sometimes win! |

---

## 7. Quick Interview Q&A Cheat-Sheet

1. **“Why didn’t you use a random 80/20 split or XGBoost?”**  
   Time series observations are autocorrelated (`r(7) = 0.758`). Random splits cause severe look-ahead leakage. Under the univariate `Total`-only constraint, statistical models (SARIMA/ETS) evaluated via **rolling-origin validation** are transparent, produce analytical prediction intervals, and avoid unnecessary complexity.
2. **“What was your most important data-cleaning catch?”**  
   Two hidden traps: **(a)** **`2026-11-13`–`18`** logged **133 consecutive zeros** (a sensor outage masked as zero traffic, NOT real zero ridership), right inside the recent validation window; and **(b)** **`2025-07-01 00:00`** had an abrupt **West ↔ East sidewalk split reversal** (`31.2% → 74.1%` East share at 5 PM).
3. **“Why did `SARIMA(0,1,1)(0,1,1,7)` beat `Seasonal Naive`, yet `Hourly Seasonal Naive` beat `Holt-Winters (s=168)`?”**  
   At daily scale, smoothing dampens single-day shocks (like Thanksgiving = `765`) so parsimonious models reduce RMSE by **23.4%**. At hourly scale, `s=168` requires 168 seasonal parameters; fitting them on limited history overfits overnight variance, so the **simple lag-168 baseline wins honestly**.
4. **“What does residual autocorrelation in `(0,1,1)(0,1,1,7)` mean?”**  
   Its **weekly** residual ACF is virtually zero (`r_7 = -0.012`), meaning weekly seasonality is captured cleanly. The remaining short-lag correlation comes from **multi-day weather persistence** (rainy days cluster), which adding an AR(1) term in `SARIMA(1,1,1)(0,1,1,7)` removes (`Ljung-Box p = 0.80` at lag 14).
5. **“How would these exact skills apply to a SaaS product like Kovai.co’s Document360?”**  
   *(Methodological transfer — note this dataset contains no Document360 customer data.)* Forecasting article views/Eddy AI queries, auditing telemetry gaps vs. genuine zero-result searches, detecting instrumentation breaks vs. real usage spikes, and enforcing leakage-free rolling validation before shipping predictive analytics features.
