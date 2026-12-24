# Project Specification: Supply Chain & Freight Demand Forecasting Engine

> **Operating Company (Synthetic Case Study):** *Meridian Global Freight & Supply Co.*  
> **Target Roles:** Senior Data Analyst · Business Intelligence (BI) Analyst · Supply Chain / Operations Analyst  
> **Budget Constraint:** 100% Free Open-Source Stack (`$0` strict)  
> **Version:** 1.1 (Baseline Approved — Option A Calendar & Governance Refinements Locked)

---

## 1. Executive Summary & Business Context

*Meridian Global Freight & Supply Co.* is a mid-market cross-border EXIM freight and B2B wholesale distributor managing **12 core SKUs** across **4 product categories** shipped over **6 international ocean/air trade lanes** (Asia ↔ US/EU and India ↔ EU/SEA).

### Core Business Problems
1. **Asymmetric Forecast Penalty:** Under-forecasting triggers stockouts and emergency air-freight expediting (**3.5×** more expensive per unit than over-forecasting / warehouse holding + port demurrage). Standard symmetric error metrics (`RMSE` / `MAPE`) select sub-optimal models that cost the business six figures annually.
2. **Volatile Port & Freight Lead Times:** Port congestion, customs clearance delays, and seasonal factory shutdowns (Chinese New Year, Q4 Peak Shipping, Golden Week) create lead-time variance that breaks naive static safety-stock rules (`14 days of cover`).
3. **Unmonitored Model Decay:** Demand regime shifts and freight rate spikes silently degrade forecast accuracy unless monitored weekly via statistical drift tests (`PSI` + `KS-Test`) and automated executive reporting.
4. **Mode-Shift Blind Spots:** Operations teams default to Ocean FCL even when port dwell, demurrage, and stockout exposure make partial **Air-Bridge** or alternate-lane rerouting cheaper on a Total Landed Cost basis.

### Solution Overview
An end-to-end, zero-cost (`$0`) forecasting, inventory optimization, freight arbitrage, and drift-monitoring platform delivering:
- **Deterministic 3-year weekly dataset** (`2023-01-09` through `2025-12-29`, **156 exact Mondays**, `seed=42`) with 6 audited real-world supply chain signals.
- **Leakage-free expanding-window backtesting** comparing **Seasonal Naive vs. SARIMA vs. Prophet vs. XGBoost** ranked by **Business-Weighted Asymmetric Cost (`$`)** and **WAPE**.
- **STL Seasonality Decomposition** separating Trend, Seasonal, and Residual shocks (`|z| > 2.5 MAD`).
- **Stochastic Safety Stock, Reorder Point (ROP), and EOQ Simulator** incorporating both demand variance and lead-time variance.
- **Freight Trade-Lane Arbitrage Engine** comparing Ocean FCL, Ocean LCL, and Air Freight on Total Landed Cost + Demurrage Exposure.
- **Automated Weekly Drift Detection & 3-Page Executive PDF Generator** (`PSI`, out-of-sample `KS-Test`, rolling WAPE/Bias, auto-retrain flags) compiled purely in Python (`reportlab` + `matplotlib`) and scheduled via GitHub Actions.
- **5-Tab Interactive Streamlit Executive App** deployed free on Streamlit Community Cloud.

---

## 2. Tech Stack & Zero-Cost Constraints (`$0` Strict)

| Layer | Technologies | Notes |
| --- | --- | --- |
| **Language & Env** | Python **3.12** (`.venv`), `pyproject.toml`, `requirements.txt`, `runtime.txt` | Pinned cross-platform wheels (Windows + Linux CI + Streamlit Cloud) |
| **Data & Forecasting** | `pandas`, `numpy`, `scipy`, `statsmodels` (SARIMAX + STL), `prophet`, `xgboost`, `scikit-learn`, `pyarrow` | Pre-built Prophet/CmdStan wheels; harmonic SARIMAX for bounded runtime |
| **Visualization & PDF** | `plotly`, `matplotlib`, `reportlab` | Automated 3-page PDF — no headless browser required |
| **Web App & Hosting** | `streamlit` (Streamlit Community Cloud) | Reads pre-computed Parquet artifacts in `data/processed/` (`< 2s` cold boot, zero live training) |
| **Testing & CI/CD** | `pytest` + GitHub Actions (`.github/workflows/weekly_drift_pipeline.yml`) | Runs Monday `06:00 UTC` + `workflow_dispatch`; uploads `reports/weekly_drift_report.pdf` artifact |
| **Paid Services** | **None (`$0`)** | No paid APIs, BI licenses, or managed databases |

---

## 3. Repository Architecture

```text
supply-chain-demand-forecasting/
├── .github/
│   └── workflows/
│       └── weekly_drift_pipeline.yml   # Weekly pytest + drift audit + PDF artifact upload
├── .streamlit/
│   └── config.toml                     # Clean light executive theme
├── data/
│   ├── raw/                            # Synthetic weekly demand, freight rates, dimension CSVs
│   └── processed/                      # Backtest results, forecasts, STL, arbitrage & drift Parquets
├── docs/
│   ├── PROJECT_SPEC.md                 # This specification
│   ├── methodology.md                  # Mathematical formulation, CV design & leakage audit
│   └── assets/                         # Static PNG charts (model arena, STL, drift, arbitrage)
├── reports/
│   └── weekly_drift_report.pdf         # Automated 3-page executive drift & accuracy PDF
├── src/
│   ├── __init__.py
│   ├── metrics.py                      # Single source of truth: WAPE, Bias, Asymmetric Cost, SS, ROP, EOQ, PSI
│   ├── generate_data.py                # Deterministic synthetic generator (seed=42, 156 weeks)
│   ├── feature_engineering.py          # Leakage-free lags, rolling stats, Fourier/holiday features
│   ├── train_backtest.py               # Expanding-window CV: Seasonal Naive vs. SARIMA vs. Prophet vs. XGBoost
│   ├── seasonality_analysis.py         # STL decomposition + MAD residual shock detector
│   ├── inventory_simulator.py          # Stochastic Safety Stock, ROP, EOQ & sawtooth simulation engine
│   ├── freight_arbitrage.py            # 6-lane Ocean FCL/LCL vs. Air Total Landed Cost & demurrage engine
│   ├── drift_monitor.py                # PSI, out-of-sample KS-Test, rolling WAPE/Bias drift audit
│   └── generate_drift_pdf.py           # Automated executive PDF report generator (ReportLab + Matplotlib)
├── tests/
│   ├── __init__.py
│   └── test_forecasting.py             # Pytest suite: determinism, leakage, metrics, SS/ROP, PSI, PDF smoke test
├── app.py                              # 5-Tab Streamlit Executive Command Center
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── runtime.txt                         # Pins Python 3.12 on Streamlit Community Cloud
└── README.md                           # Executive README with badges, architecture diagram & findings
```

---

## 4. Synthetic Dataset Design & Planted Signals (`src/generate_data.py`)

### Time Horizon & Governance Rules
- **Time Horizon:** **156 exact weekly periods** (Monday week-start `ds` from **`2023-01-09`** through **`2025-12-29`** inclusive — Option A approved).
- **Forward Horizon:** 12 weekly Mondays (`2026-01-05` through `2026-03-23`).
- **Determinism:** Strictly seeded (`np.random.default_rng(42)`); consecutive runs must produce byte-identical MD5 hashes.
- **Temporal Anchor Rule:** All rolling windows, backtest cutoffs, and drift checks **MUST** anchor to `MAX(ds)` (or `--as-of-date`), never `date.today()` or `CURRENT_DATE`.

### Entity & Fact Schemas

#### `dim_sku.csv` (12 SKUs across 4 Categories)
*Categories:* `Industrial Electronics`, `Apparel & Textiles`, `Home & Kitchen Hardware`, `Cold-Chain Packaging` (3 SKUs each).

Columns:
- `sku_id`, `sku_name`, `category`, `unit_cost_usd`, `unit_selling_price_usd`, `unit_weight_kg`, `units_per_feu`, `unit_cbm` (`round(FEU_USABLE_CBM / units_per_feu, 4)` where `FEU_USABLE_CBM = 67.0`), `stockout_expedite_cost_usd` (`3.0×–4.2×` `weekly_holding_cost_usd`), `weekly_holding_cost_usd`, `ordering_cost_usd`, `primary_lane_id`, `drift_target_flag` *(audit metadata only — never used as a model feature)*.

#### `dim_trade_lane.csv` (6 EXIM Trade Lanes)

| `lane_id` | Origin Port | Destination Port | Base Ocean Transit | Base Air Transit |
| --- | --- | --- | ---: | ---: |
| `LANE-01` | Shanghai (`CNSHA`) | Los Angeles (`USLAX`) | 18d | 4d |
| `LANE-02` | Nhava Sheva (`INNSA`) | Rotterdam (`NLRTM`) | 24d | 4d |
| `LANE-03` | Shenzhen (`CNSZX`) | Savannah (`USSAV`) | 28d | 5d |
| `LANE-04` | Kolkata/Haldia (`INCCU`) | Singapore (`SGSIN`) | 7d | 2d |
| `LANE-05` | Hamburg (`DEHAM`) | New York (`USNYC`) | 14d | 3d |
| `LANE-06` | Busan (`KRPUS`) | Long Beach (`USLGB`) | 16d | 4d |

Columns:
- `lane_id`, `origin_port`, `destination_port`, `region_pair`, `base_ocean_transit_days`, `base_air_transit_days`, `free_demurrage_days`, `daily_demurrage_usd_per_feu`, `customs_duty_pct`, `base_ocean_feu_usd`, `base_air_usd_per_kg`.

#### `fact_weekly_demand.csv` (12 SKUs × 156 weeks = **1,872 rows**)
- `ds`, `sku_id`, `lane_id`, `actual_units`, `promo_flag`, `holiday_event`, `freight_rate_index`, `port_dwell_days`, `effective_lead_time_days`.

#### `fact_freight_rates.csv` (6 lanes × 156 weeks = **936 rows**)
- `ds`, `lane_id`, `ocean_fcl_usd_per_feu`, `ocean_lcl_usd_per_cbm`, `air_usd_per_kg`, `port_congestion_index`, `port_dwell_days`, `carrier_on_time_pct`.

### 6 Planted Business Signals (Programmatically Audited)

| # | Signal | Specification & Pass Criteria |
| --- | --- | --- |
| 1 | **Q4 Peak Shipping Surge** | ISO weeks 40–50 exhibit **+35% to +55%** seasonal demand uplift and **+25% to +45%** ocean spot-rate inflation. |
| 2 | **Chinese New Year (CNY) Supply Dip** | Late Jan / early Feb weeks show **-20% to -30%** volume contraction on China-origin lanes (`LANE-01`, `LANE-03`) accompanied by pre-CNY pull-forward spikes in early January. |
| 3 | **Q3 2025 Port Congestion Shock** | Weeks 28–36 of 2025 on `LANE-01` & `LANE-02` add **+6 to +11 days** of port dwell time, breaching free-demurrage thresholds and creating measurable Air-Bridge arbitrage windows on high-margin SKUs. |
| 4 | **Late-2025 Demand Regime Shift** | Final 8 weeks (`2025-11-10` to `2025-12-29`) inject a structural **+18%** demand shift + elevated freight rate variance on **3 target SKUs**, triggering `PSI > 0.25` and `RETRAIN_RECOMMENDED` (remaining **9 SKUs** stay stable). |
| 5 | **Asymmetric Cost Winner Separation** | Promo/freight elasticities and newsvendor quantile modeling allow XGBoost/Prophet to beat Seasonal Naive by **≥ 15%** on out-of-sample Asymmetric Cost (`$`), with at least one model ranking differently on `RMSE` vs. Asymmetric Cost. |
| 6 | **Zero Invalid Values** | Strictly positive demand (`actual_units > 0`), non-negative dwell days, zero NaNs in raw tables, exact 7-day Monday continuity across all 156 weeks. |

---

## 5. Single Source of Truth: Mathematical Formulas (`src/metrics.py`)

Every Python script, backtest table, Pytest assertion, PDF table, and Streamlit KPI **MUST** import these exact formulas from `src/metrics.py`:

| Metric / Constant | Exact Formula | Edge-Case / Governance Rule |
| --- | --- | --- |
| **`FEU_USABLE_CBM`** | `67.0` m³ | Standard 40' High-Cube usable volume for `unit_cbm` derivation |
| **WAPE** | `SUM(abs(y_true - y_pred)) / NULLIF(SUM(y_true), 0)` | Never use raw MAPE on low-volume SKUs; returns `NaN` if `SUM(y_true) == 0` |
| **Forecast Bias** | `SUM(y_pred - y_true) / NULLIF(SUM(y_true), 0)` | Positive = over-forecast; Negative = under-forecast |
| **RMSE** | `sqrt(MEAN((y_true - y_pred)^2))` | Reported alongside WAPE for technical completeness |
| **Asymmetric Business Cost (`$`)** | `SUM(MAX(0, y_true - y_pred) * c_under + MAX(0, y_pred - y_true) * c_over)` | `c_under = stockout_expedite_cost_usd`; `c_over = weekly_holding_cost_usd` (`3.0–4.2×` ratio) |
| **Newsvendor Critical Fractile** | `alpha* = c_under / (c_under + c_over)` | Analytical optimal quantile for `XGBoost` `reg:quantileerror` |
| **Cost Savings vs. Naive** | `Cost_Naive - Cost_Model` and `(Cost_Naive - Cost_Model) / Cost_Naive` | Primary executive value metric |
| **Stochastic Safety Stock (`SS`)** | `Z * sqrt((avg_lt_w * sigma_d_w^2) + (avg_d_w^2 * sigma_lt_w^2))` | `Z = scipy.stats.norm.ppf(CSL)`; lead time converted via `days / 7.0` |
| **Reorder Point (`ROP`)** | `(avg_d_w * avg_lt_w) + SS` | Operational order trigger is `ceil(ROP)` |
| **EOQ** | `sqrt((2 * annual_demand * ordering_cost) / annual_holding_cost)` | `annual_holding_cost = weekly_holding_cost * 52` |
| **Demurrage Cost / FEU** | `MAX(0, port_dwell_days - free_demurrage_days) * daily_demurrage_usd_per_feu` | Zero when `port_dwell_days <= free_demurrage_days` |
| **Total Landed Cost / Unit** | `unit_cost + freight_per_unit + (unit_cost * customs_duty_pct) + demurrage_per_unit + pipeline_carrying_cost` | `pipeline_carrying_cost = (effective_lead_time_days / 7.0) * weekly_holding_cost_usd` |
| **PSI (Drift)** | `SUM((actual_pct - expected_pct) * ln(actual_pct / expected_pct))` over 10 quantile bins | Smooth zero-count bins with `eps = 1e-4` & renormalize; `< 0.10` Stable, `0.10–0.25` Moderate, `> 0.25` Significant Drift |

---

## 6. Modeling, Validation & Zero-Leakage Protocol (`src/train_backtest.py`)

### Strict Expanding-Window Temporal Cross-Validation
3 rolling expanding-window folds (`h = 8` weeks each, covering the final 24 weeks out-of-sample):

| Fold | Train Weeks | Test Weeks | Role |
| --- | --- | --- | --- |
| **Fold 1** | Weeks `1..132` | Weeks `133..140` | OOS Backtest + Drift KS Baseline |
| **Fold 2** | Weeks `1..140` | Weeks `141..148` | OOS Backtest + Drift KS Baseline |
| **Fold 3** | Weeks `1..148` | Weeks `149..156` | OOS Backtest + Drift KS Current Window |

### Zero-Leakage Guarantee
- All lag features (`lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_13`, `lag_52`) and rolling features (`roll_mean_4w`, `roll_std_4w`, `roll_mean_12w`) for horizon `h` **MUST** use only data available at forecast origin `t` (or recursive step-ahead predictions) — never test-fold actuals.
- Exogenous variables in test folds are restricted to known-in-advance calendar/promo/holiday flags and lagged (`origin_ds`) freight/port indices.
- Pytest includes an automated leakage test confirming zero dependency between mutated test-fold targets and training feature matrices / predictions.

### 4 Competing Models (Per SKU + Portfolio Aggregate)
1. **Seasonal Naive:** `y_hat(t) = y(t - 52)` (benchmark).
2. **SARIMA (`statsmodels` `SARIMAX`):** Compact harmonic dynamic regression (`order=(1, 1, 1)` with annual Fourier terms `K=2` + known exogenous regressors, `enforce_stationarity=False`, `enforce_invertibility=False`, `maxiter=100`, graceful fallback to `order=(1, 0, 0)` / Seasonal Naive if non-convergent).
3. **Prophet:** Yearly seasonality + custom holiday calendar (`Pre_CNY`, `CNY`, `Q4_Peak`, `Golden_Week`) + `promo_flag` regressor + 80% / 95% prediction intervals.
4. **XGBoost (`xgboost.XGBRegressor`):** Recursive gradient boosted trees using lagged demand, rolling statistics, cyclical week sin/cos, promo flags, and lagged freight/dwell features — trained with the analytical **newsvendor critical-fractile quantile objective** (`objective="reg:quantileerror"`, `alpha* = c_under / (c_under + c_over)`) + residual-calibrated 80% / 95% prediction intervals.

### Forward 12-Week Production Forecast
Refit each SKU's Champion Model (lowest out-of-sample Business-Weighted Asymmetric Cost) on all **156 weeks** to produce a 12-week forward forecast (**`2026-01-05` to `2026-03-23`**) with 80% and 95% confidence bands saved to `data/processed/forward_forecasts.parquet`.

---

## 7. Automated Weekly Drift Monitor & Executive PDF

### Drift Monitor (`src/drift_monitor.py`)
- **Feature PSI Window:** Reference Baseline = weeks `105..148` (prior 44 weeks) vs. Current Window = weeks `149..156` (final 8 weeks, `2025-11-10` to `2025-12-29`). Computed on `actual_units`, `freight_rate_index`, and `port_dwell_days`.
- **Two-Sample KS-Test (`scipy.stats.ks_2samp`):** Strictly **out-of-sample** champion residuals comparing **Folds 1–2** (16 weeks: `133..148`) vs. **Fold 3** (8 weeks: `149..156`) to prevent in-sample overfitting bias (`p < 0.05` flags residual shift).
- **Rolling 4-Week WAPE & Bias:** Final 4 weeks (`153..156`) vs. SLA thresholds (`WAPE > 18%` or `|Bias| > 8%`).
- **Status Classification:** `HEALTHY`, `MONITOR`, or `RETRAIN_RECOMMENDED`.

### Executive PDF (`reports/weekly_drift_report.pdf`)
3-page boardroom-styled PDF built purely with `reportlab` + high-DPI embedded `matplotlib` charts:
- **Page 1 — Executive Summary:** KPI strip, Fleet Health banner (`RETRAIN_RECOMMENDED` / `MONITOR` / `HEALTHY`), Champion Model Leaderboard & Asymmetric Cost Savings vs. Naive.
- **Page 2 — Drift Audit:** Per-SKU table (`PSI`, `KS p-value`, Rolling `WAPE`, `Bias`, status badge) + PSI Bar Chart highlighting drifted SKUs.
- **Page 3 — Freight Arbitrage & Actions:** 6-lane Ocean vs. Air Landed Cost & Demurrage Exposure + Top 3 Prioritized Operational Actions.

---

## 8. 5-Tab Interactive Streamlit Executive App (`app.py`)

- **Theme:** Clean light executive layout (`.streamlit/config.toml` `base = "light"`), explicit high-contrast KPI card CSS (zero clipped titles/labels), **zero live model training** (reads pre-computed `data/processed/*.parquet` for `< 2s` cold boot).
- **Sidebar Controls:** SKU Selector (`All` / Individual SKU), Category Filter, Trade-Lane Filter, and **Download Weekly Drift PDF** button (`reports/weekly_drift_report.pdf`).

| Tab | Title | Key Visuals & Controls |
| :---: | --- | --- |
| **1** | **Executive Forecast Command** | 5 KPI cards (Champion WAPE, Bias, Annualized Asymmetric Cost Savings, Drift Alerts, Avg Lead Time) + 156w historical & 12w forward Plotly chart with 80%/95% bands |
| **2** | **Model Arena (Prophet vs. SARIMA vs. XGBoost)** | Leaderboard ranked by Asymmetric Cost (`$`), grouped bar chart comparing Asymmetric Cost vs. RMSE, per-SKU champion matrix |
| **3** | **Seasonality Decomposition (STL) & Shocks** | 4-panel interactive Plotly STL chart (Observed, Trend, Seasonal, Residual) with `|z| > 2.5` MAD shock markers & CNY / Q4 callouts |
| **4** | **Safety Stock, ROP & Working Capital Simulator** | Live sliders (CSL `85%–99.5%`, Lead-Time Shock `+0 to +21d`, Demand Surge `-20% to +40%`, Cost Ratio) → live KPIs + 12-week Inventory Sawtooth simulation |
| **5** | **Freight Trade-Lane Arbitrage & Drift Monitor** | 6-lane Ocean FCL vs. LCL vs. Air TLC table, Demurrage Hotspot chart, Air-Bridge recommendations, live PSI / KS-Test drift table |

---

## 9. Verification & Definition of Done

- [ ] Every Python module passes `py_compile`.
- [ ] `pytest tests/test_forecasting.py -v` passes **100%** (determinism, zero leakage, asymmetric cost math, stochastic SS/ROP/EOQ, PSI bounds, and 3-page PDF smoke test).
- [ ] `app.py` verified via browser QA with `0` tracebacks / `0` console errors across all 5 tabs and interactive sliders.
- [ ] `README.md` includes Streamlit badge, GitHub Actions badge, architecture diagram, verified business findings, and embedded charts from `docs/assets/`.
- [ ] Zero secrets tracked; clean git history ready for public GitHub repo (`supply-chain-demand-forecasting`).
