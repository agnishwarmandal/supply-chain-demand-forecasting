# Technical Methodology — Supply Chain & Freight Demand Forecasting Engine

This appendix documents the mathematical formulations, validation design, zero-leakage controls, and statistical governance decisions enforced across *Meridian Global Freight & Supply Co.*

---

## 1. Temporal Horizon & Anchor Governance

- **Historical Horizon:** 156 exact weekly Mondays from `2023-01-09` through `2025-12-29` (`Option A`).
- **Forward Production Horizon:** 12 weekly Mondays from `2026-01-05` through `2026-03-23`.
- **Temporal Anchor Rule:** All rolling windows, CV splits, drift comparisons, and report stamps anchor strictly to `MAX(ds)` (or `--as-of-date`), never `date.today()` or `datetime.now()`.
- **Determinism:** Single `np.random.default_rng(42)` seed across synthetic generation, yielding byte-identical MD5 hashes across consecutive runs.

---

## 2. Single Source of Truth (`src/metrics.py`)

| Metric | Exact Formula | Governance Rule |
| --- | --- | --- |
| **WAPE** | $\dfrac{\sum \lvert y_t - \hat{y}_t \rvert}{\sum y_t}$ | Returns `NaN` when $\sum y_t = 0$; avoids raw MAPE distortion |
| **Forecast Bias** | $\dfrac{\sum (\hat{y}_t - y_t)}{\sum y_t}$ | Positive = over-forecast; Negative = under-forecast |
| **RMSE** | $\sqrt{\dfrac{1}{n}\sum (y_t - \hat{y}_t)^2}$ | Reported alongside WAPE for technical rank comparison |
| **Asymmetric Business Cost** | $\sum \big[\max(0, y_t - \hat{y}_t)\, c_{\text{under}} + \max(0, \hat{y}_t - y_t)\, c_{\text{over}}\big]$ | $c_{\text{under}} / c_{\text{over}} \in [3.19, 4.00]$ (expedite vs. holding) |
| **Newsvendor Critical Fractile** | $\alpha^* = \dfrac{c_{\text{under}}}{c_{\text{under}} + c_{\text{over}}}$ | Analytical optimal quantile for asymmetric loss |
| **Stochastic Safety Stock (`SS`)** | $Z_{\text{CSL}} \sqrt{\bar{L}_w \sigma_{d,w}^2 + \bar{d}_w^2 \sigma_{L,w}^2}$ | Lead-time days converted via `/ 7.0` to match weekly demand |
| **Reorder Point (`ROP`)** | $\bar{d}_w \bar{L}_w + \text{SS}$ | Operational order trigger is $\lceil \text{ROP} \rceil$ |
| **EOQ** | $\sqrt{\dfrac{2 (52 \bar{d}_w) K}{52 h_w}}$ | Explicit 52-week annualization |
| **Demurrage / FEU** | $\max(0, \text{dwell} - \text{free}) \times r_{\text{dem}}$ | Zero when `port_dwell_days <= free_demurrage_days` |
| **Total Landed Cost / Unit** | $c_{\text{unit}} + f_{\text{unit}} + c_{\text{unit}} d_{\text{customs}} + \text{dem}_{\text{unit}} + \dfrac{L_{\text{eff}}}{7} h_w$ | Includes pipeline carrying cost |
| **PSI** | $\sum (p_i - q_i)\ln(p_i / q_i)$ | Quantile bins derived from baseline; zero bins smoothed by $\varepsilon = 10^{-4}$ and renormalized |

---

## 3. Expanding-Window Cross-Validation & Zero-Leakage Protocol

Three rolling expanding-window folds (`h = 8` weeks each, 24 out-of-sample weeks total):

- **Fold 1:** Train weeks `1..132` (`2023-01-09..2025-07-14`) → Test weeks `133..140` (`2025-07-21..2025-09-08`)
- **Fold 2:** Train weeks `1..140` (`2023-01-09..2025-09-08`) → Test weeks `141..148` (`2025-09-15..2025-11-03`)
- **Fold 3:** Train weeks `1..148` (`2023-01-09..2025-11-03`) → Test weeks `149..156` (`2025-11-10..2025-12-29`)

### Zero-Leakage Controls
- **Explicit Allowlist (`FEATURE_COLS`):** Includes only known-in-advance calendar/Fourier/holiday/promo indicators, strictly lagged demand (`lag_1, 2, 4, 8, 13, 52`, `promo_flag_lag52`), `.shift(1)` rolling stats (`roll_mean_4w`, `roll_std_4w`, `roll_mean_12w`), and `origin_ds` freight/dwell snapshots.
- **Forbidden Columns:** `actual_units`, contemporaneous `freight_rate_index`, contemporaneous `port_dwell_days`, `effective_lead_time_days`, and `drift_target_flag` are physically excluded and asserted absent in `pytest`.
- **Recursive Multi-Step Rollout:** At horizon step `h`, predicted `y_hat` is fed back into the lag buffer while `origin_ds` freight/dwell snapshots are carried forward. Perturbing test-fold `actual_units` by `100×` yields bit-identical training matrices and predictions.

---

## 4. Model Design Rationale

1. **Seasonal Naive (`y_hat(t) = y(t - 52)`):** Unbiased seasonal benchmark ignoring promos, growth, and freight elasticity.
2. **Compact Harmonic SARIMAX (`order=(1, 1, 1)`):** Directly modeling `seasonal_order=(p, d, q, 52)` creates a high-dimensional state space that hangs on short series (`~2.5` cycles). Using annual Fourier harmonics (`K = 2`) plus standardized exogenous regressors (`maxiter=250`, L-BFGS) runs all 48 fits in seconds and achieves **91.7% convergence** with clean fallback to `order=(1, 0, 0)` → Seasonal Naive.
3. **Prophet (`seasonality_mode="multiplicative"`):** Models yearly seasonality, custom EXIM holiday events (`Pre_CNY`, `CNY`, `Golden_Week`, `Q4_Peak`), and `promo_flag` regressor with `mcmc_samples=0` (fast MAP inference) and native 95%/80% intervals.
4. **Newsvendor-Quantile XGBoost (`reg:quantileerror`):**
   - Predicting raw units on ~80–104 training rows clips unseen Q4 peaks. Modeling the **multiplicative YoY log-ratio** $\log(y_t / y_{t-52})$ allows shallow regularized trees (`max_depth=3`) to extrapolate trend and peak volume cleanly.
   - An unbiased squared-error companion model rolls forward the recursive lag buffer so quantile bias does **not** compound over `h = 8..12` weeks, while the quantile model outputs the analytical newsvendor critical fractile $\alpha^* = c_{\text{under}} / (c_{\text{under}} + c_{\text{over}})$.

---

## 5. 3-Cycle STL MAD Safeguard

On series with exactly 3 seasonal cycles (`N = 156, period = 52`), `STL(..., robust=True)` assigns near-unit IRLS weights to the middle observation of each `(w, w+52, w+104)` triplet, collapsing `MAD` toward `0`. Whenever `1.4826 * MAD < 0.15 * std(residual)`, `_compute_robust_sigma(...)` falls back cleanly to sample `std(ddof=1)` so modified Z-scores remain well-scaled (`|z| <= 6.02`) across all 13 series while retaining outlier-resistant seasonal/trend extraction.

---

## 6. Statistical Drift Governance (PSI + Out-of-Sample KS-Test)

- **YoY Deseasonalization:** Because 5 of the final 8 weeks (`2025-11-10..2025-12-29`) fall inside Q4 Peak (`W46–W50`), raw non-deseasonalized demand and freight PSI produce false seasonal alarms. Both demand and freight PSI evaluate **YoY ratios** (`x_t / x_{t-52}`).
- **Pigeonhole Principle Mitigation:** Placing `8` current-window observations into `10` quantile bins (`eps = 1e-4`) guarantees at least `2` empty bins (`PSI >= 1.38` even under zero drift). Therefore:
  - Per-SKU monitoring uses **5 quantile bins** corroborated by out-of-sample residual shift (`KS p < 0.10`) or SLA breach (`|4w Bias| > 8%` or `4w WAPE > 18%`).
  - **Cohort-level 10-bin YoY PSI** (`24` drifted obs vs. `132` baseline; `72` stable obs vs. `396` baseline) is logged transparently in `data/processed/drift_summary.json` (`2.723` drifted vs. `0.074` stable).
- **Out-of-Sample KS-Test:** Compares Champion residuals from **Folds 1–2 (16 weeks)** vs. **Fold 3 (8 weeks)** so in-sample overfitting never triggers false drift alerts.
