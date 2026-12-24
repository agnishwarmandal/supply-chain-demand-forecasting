# Supply Chain & Freight Demand Forecasting Engine

[![Weekly Drift Pipeline](https://github.com/agnishwarmandal/supply-chain-demand-forecasting/actions/workflows/weekly_drift_pipeline.yml/badge.svg)](https://github.com/agnishwarmandal/supply-chain-demand-forecasting/actions/workflows/weekly_drift_pipeline.yml)
[![Streamlit Cloud](https://img.shields.io/badge/Streamlit%20Cloud-Live%20App-0F4C81)](https://supply-chain-demand-forecasting-8142.streamlit.app/)
![Python 3.12](https://img.shields.io/badge/Python-3.12-0D9488)
![Zero Cost Stack](https://img.shields.io/badge/Stack-%240%20Open%20Source-475569)

End-to-end, 100% free-stack (`$0`) forecasting, stochastic inventory optimization, EXIM freight trade-lane arbitrage, and automated statistical drift-monitoring platform built for **Meridian Global Freight & Supply Co.** *(synthetic 12-SKU, 6-lane cross-border distribution case study, `2023-01-09` to `2025-12-29`, `seed=42`)*.

> **Quick Links:** [Live Streamlit App](https://supply-chain-demand-forecasting-8142.streamlit.app/) · [Weekly Executive Drift Report (PDF)](reports/weekly_drift_report.pdf) · [Technical Methodology](docs/methodology.md) · [Project Specification](docs/PROJECT_SPEC.md)

---

## Executive Business Impact Summary

| Business Lever | Key Result (Verified Out-of-Sample) |
| --- | --- |
| **Forecast Accuracy (SKU Champions)** | **`6.51%` WAPE** · **`+0.78%` Bias** across 24 out-of-sample weeks (`12` SKUs) |
| **Asymmetric Cost vs. RMSE Rank Reversal** | **`SARIMA` wins RMSE (`#1: 43.28`)**, while **`Prophet` wins Business-Weighted Asymmetric Cost (`#1: $29,010`, `+53.1%` vs. Naive)** |
| **Annualized Forecast Cost Savings** | **`$79,229` / yr** *(SKU-champion portfolio, `24w OOS × 52/24`)* vs. Seasonal Naive |
| **Working Capital Optimization (@ 95% CSL)** | **`$436,132`** optimal working capital — **`$319,429` freed** vs. static 14-day cover |
| **Q3 2025 Congestion & Air-Bridge Arbitrage** | **`50` Q3 2025 `AIR_BRIDGE` windows** (`792` total; `LANE-01` `$1,822/FEU` & `LANE-02` `$1,467/FEU` avg demurrage; `$633,657` est. historical savings) |
| **Automated Drift Detection** | **`100%` precision / `100%` recall** flagging the 3 regime-shifted SKUs (`SKU-01`, `SKU-02`, `SKU-09`); cohort 10-bin YoY PSI **`2.723` vs. `0.074`** |

---

## Architecture

```mermaid
flowchart LR
    G["src/generate_data.py<br/>156w Deterministic Data<br/>(seed=42, 6 Signal Audits)"] --> R["data/raw/*.csv"]
    M["src/metrics.py<br/>Single Source of Truth"] --> G
    R --> F["src/feature_engineering.py<br/>Zero-Leakage Lags &amp; Calendar"]
    F --> T["src/train_backtest.py<br/>3-Fold CV: Naive vs SARIMA<br/>vs Prophet vs XGBoost"]
    R --> S["src/seasonality_analysis.py<br/>Robust STL + MAD Shocks"]
    R --> I["src/inventory_simulator.py<br/>Stochastic SS / ROP / EOQ"]
    R --> A["src/freight_arbitrage.py<br/>6-Lane FCL / LCL / Air TLC"]
    T --> D["src/drift_monitor.py<br/>YoY PSI + OOS KS-Test"]
    D --> P["src/generate_drift_pdf.py<br/>3-Page Executive PDF"]
    T --> P
    A --> P
    I --> P
    T --> W["app.py<br/>5-Tab Streamlit Dashboard<br/>(&lt;2s Pre-Computed Boot)"]
    S --> W
    I --> W
    A --> W
    D --> W
```

---

## Key Analytical Findings & Visuals

### 1. Model Arena — Why Asymmetric Cost Beats RMSE
Under a **3.19×–4.00×** stockout-expedite-to-holding cost ratio, **SARIMA** achieves the lowest symmetric error (`RMSE = 43.28`), yet **Prophet** delivers lower total business cost (`$29,010` vs. `$30,312`, **`+53.1%` savings vs. Seasonal Naive**) and **XGBoost** (newsvendor critical-fractile `reg:quantileerror`) captures **3 SKU champions** including 2 high-expedite drifted SKUs (`SKU-01`, `SKU-09`).

![Model Arena — Asymmetric Cost vs RMSE](docs/assets/model_arena.png)

### 2. STL Seasonality Decomposition & Robust MAD Shocks
Strong 52-week annual seasonality (**Seasonal Strength `0.96`**) dominated by Q4 Peak (`W40–W50`, **`+42.4%` demand**, **`+35.6%` spot rates**) and China-lane CNY contractions (`-22.4%`), with **`8` portfolio shocks** (`101` total across 13 series) flagged at `|modified Z| > 2.5`.

![Portfolio STL Seasonality Decomposition](docs/assets/stl_decomposition.png)

### 3. 6-Lane EXIM Freight Arbitrage & Q3 2025 Demurrage Hotspots
During Q3 2025 (`W28–W36`), port congestion adds **`+8.61 days`** of dwell on `LANE-01` and `LANE-02`, generating **`$1,822/FEU`** and **`$1,467/FEU`** average demurrage and opening **`50` Q3 `AIR_BRIDGE` windows** where Air Freight beats Ocean FCL on stockout-risk-adjusted Total Landed Cost.

![6-Lane Freight Arbitrage and Demurrage](docs/assets/freight_arbitrage.png)

### 4. Automated Weekly Drift Audit (PSI + Out-of-Sample KS-Test)
YoY-deseasonalized demand & freight PSI combined with strictly out-of-sample KS residual tests (`Folds 1–2` vs. `Fold 3`) flags **`SKU-01`**, **`SKU-02`**, and **`SKU-09`** as **`RETRAIN_RECOMMENDED`** (`1` `HEALTHY`, `8` `MONITOR`) while preventing Q4 seasonal false alarms.

![Per-SKU Demand Drift Audit PSI](docs/assets/drift_psi.png)

---

## Quick Start

### Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.generate_data --seed 42 --audit
.\.venv\Scripts\python.exe -m pytest tests/test_forecasting.py -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Linux / macOS
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_data --seed 42 --audit
pytest tests/test_forecasting.py -v
streamlit run app.py
```

*(All pre-computed Parquet artifacts in `data/processed/` are committed so `streamlit run app.py` boots in `< 2 seconds` with zero live model training.)*

---

## Repository Structure

```text
supply-chain-demand-forecasting/
├── .github/workflows/weekly_drift_pipeline.yml  # Weekly cron + PDF artifact upload
├── .streamlit/config.toml                       # Light executive theme
├── data/
│   ├── raw/                                     # 4 deterministic CSV tables (seed=42)
│   └── processed/                               # Pre-computed Parquet & JSON artifacts
├── docs/
│   ├── PROJECT_SPEC.md                          # Project specification
│   ├── methodology.md                           # Formulas, CV, zero-leakage & drift math
│   └── assets/                                  # 4 high-DPI PNG charts
├── reports/weekly_drift_report.pdf              # Automated 3-page executive PDF
├── src/
│   ├── metrics.py                               # Single source of truth formulas
│   ├── generate_data.py                         # Synthetic generator + 6 signal audits
│   ├── feature_engineering.py                   # Leakage-free lags & calendar features
│   ├── train_backtest.py                        # 3-fold CV arena + 12w forward forecasts
│   ├── seasonality_analysis.py                  # Robust STL + MAD shock detector
│   ├── inventory_simulator.py                   # Stochastic SS / ROP / EOQ + 12w sawtooth
│   ├── freight_arbitrage.py                     # 6-lane FCL / LCL / Air TLC engine
│   ├── drift_monitor.py                         # YoY PSI + OOS KS-Test + 4w SLA audit
│   └── generate_drift_pdf.py                    # ReportLab 3-page PDF compiler
├── tests/test_forecasting.py                    # Comprehensive pytest suite
├── app.py                                       # 5-tab Streamlit executive dashboard
├── pyproject.toml
├── requirements.txt                             # Pinned cross-platform Python 3.12 deps
└── runtime.txt                                  # Pins Python 3.12 on Streamlit Cloud
```
