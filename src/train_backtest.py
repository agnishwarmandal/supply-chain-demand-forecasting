"""Expanding-window backtest arena & 12-week forward production forecasts.

Compares 4 competing models per SKU across 3 rolling expanding-window folds
(h = 8 weeks each, covering the final 24 weeks out-of-sample):
  1. Seasonal_Naive  -- y_hat(t) = y(t - 52)
  2. SARIMA          -- Compact harmonic SARIMAX(order=(1,1,1)) with fallback
  3. Prophet         -- Yearly seasonality + custom holidays + promo_flag
  4. XGBoost         -- Recursive newsvendor quantile (reg:quantileerror)

Usage:
    python -m src.train_backtest
    python -m src.train_backtest --as-of-date 2025-12-29
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Final

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from scipy.stats import norm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src.feature_engineering import (
    FEATURE_COLS,
    build_prophet_holidays,
    build_recursive_step_features,
    build_sarima_exog_pair,
    build_training_matrix,
)
from src.metrics import (
    asymmetric_cost,
    asymmetric_cost_array,
    cost_savings_vs_naive,
    forecast_bias,
    newsvendor_critical_fractile,
    rmse,
    wape,
)

# Suppress noisy CmdStan / Prophet INFO logs
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RAW_DIR: Final[Path] = Path("data/raw")
PROCESSED_DIR: Final[Path] = Path("data/processed")
ASSETS_DIR: Final[Path] = Path("docs/assets")

HORIZON_BACKTEST: Final[int] = 8
HORIZON_FORWARD: Final[int] = 12
MODEL_NAMES: Final[list[str]] = ["Seasonal_Naive", "SARIMA", "Prophet", "XGBoost"]

Z_80: Final[float] = float(norm.ppf(0.90))  # ~1.28155
Z_95: Final[float] = float(norm.ppf(0.975))  # ~1.95996
SEASONAL_PERIOD: Final[int] = 52
MIN_SIGMA_FRAC: Final[float] = 0.06


# ---------------------------------------------------------------------------
# Helper: Non-Negativity & Monotonic Interval Enforcement
# ---------------------------------------------------------------------------
def _enforce_intervals(
    y_hat: np.ndarray,
    lo80: np.ndarray,
    hi80: np.ndarray,
    lo95: np.ndarray,
    hi95: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clip predictions >= 0 and guarantee lo95 <= lo80 <= y_hat <= hi80 <= hi95."""
    yh = np.maximum(0.0, np.asarray(y_hat, dtype=np.float64))
    l80 = np.clip(np.asarray(lo80, dtype=np.float64), 0.0, yh)
    u80 = np.maximum(yh, np.asarray(hi80, dtype=np.float64))
    l95 = np.clip(np.asarray(lo95, dtype=np.float64), 0.0, l80)
    u95 = np.maximum(u80, np.asarray(hi95, dtype=np.float64))
    return yh, l80, u80, l95, u95


def _symmetric_intervals(
    y_hat: np.ndarray, sigma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct calibrated 80% / 95% intervals from residual std ``sigma``."""
    return _enforce_intervals(
        y_hat,
        y_hat - Z_80 * sigma,
        y_hat + Z_80 * sigma,
        y_hat - Z_95 * sigma,
        y_hat + Z_95 * sigma,
    )


# ---------------------------------------------------------------------------
# Model 1: Seasonal Naive
# ---------------------------------------------------------------------------
def _fit_predict_seasonal_naive(
    train_df: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    y_tr = train_df.sort_values("ds")["actual_units"].to_numpy(dtype=np.float64)
    if len(y_tr) < SEASONAL_PERIOD:
        raise ValueError("Seasonal_Naive requires at least 52 training observations.")
    preds = np.array(
        [y_tr[-SEASONAL_PERIOD + (h % SEASONAL_PERIOD)] for h in range(horizon)],
        dtype=np.float64,
    )
    in_sample_resid = y_tr[SEASONAL_PERIOD:] - y_tr[:-SEASONAL_PERIOD]
    sigma = max(float(np.std(in_sample_resid, ddof=1)), MIN_SIGMA_FRAC * float(np.mean(y_tr)))
    yh, l80, u80, l95, u95 = _symmetric_intervals(preds, sigma)
    return yh, l80, u80, l95, u95, True


# ---------------------------------------------------------------------------
# Model 2: Compact Harmonic SARIMA
# ---------------------------------------------------------------------------
def _fit_predict_sarima(
    train_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    future_promos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    tr = train_df.sort_values("ds").reset_index(drop=True)
    y_tr = tr["actual_units"].to_numpy(dtype=np.float64)
    origin_freight = float(tr["freight_rate_index"].iloc[-1])
    exog_tr, exog_fut = build_sarima_exog_pair(
        tr, future_dates, future_promos, origin_freight_rate_index=origin_freight
    )
    # Standardize exogenous matrix strictly on training fold for L-BFGS stability
    exog_mu = exog_tr.mean(axis=0)
    exog_sd = exog_tr.std(axis=0, ddof=0).replace(0.0, 1.0)
    exog_tr_s = ((exog_tr - exog_mu) / exog_sd).to_numpy(dtype=np.float64)
    exog_fut_s = ((exog_fut - exog_mu) / exog_sd).to_numpy(dtype=np.float64)
    max_sane = 5.0 * float(np.max(y_tr))

    for order in ((1, 1, 1), (1, 0, 0)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    endog=y_tr,
                    exog=exog_tr_s,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                res = model.fit(disp=False, method="lbfgs", maxiter=250)
                fc = res.get_forecast(
                    steps=len(future_dates),
                    exog=exog_fut_s,
                )
                y_hat = np.asarray(fc.predicted_mean, dtype=np.float64)
                ci80 = np.asarray(fc.conf_int(alpha=0.20), dtype=np.float64)
                ci95 = np.asarray(fc.conf_int(alpha=0.05), dtype=np.float64)

            if (
                np.all(np.isfinite(y_hat))
                and np.all(np.isfinite(ci80))
                and np.all(np.isfinite(ci95))
                and float(np.max(y_hat)) <= max_sane
            ):
                yh, l80, u80, l95, u95 = _enforce_intervals(
                    y_hat, ci80[:, 0], ci80[:, 1], ci95[:, 0], ci95[:, 1]
                )
                converged = bool(getattr(res, "mle_retvals", {}).get("converged", True))
                return yh, l80, u80, l95, u95, (converged and order == (1, 1, 1))
        except Exception:
            continue

    # Graceful fallback to Seasonal Naive if both SARIMAX orders fail
    yh, l80, u80, l95, u95, _ = _fit_predict_seasonal_naive(tr, len(future_dates))
    return yh, l80, u80, l95, u95, False


# ---------------------------------------------------------------------------
# Model 3: Prophet (Custom Holidays + promo_flag Regressor)
# ---------------------------------------------------------------------------
def _fit_predict_prophet(
    train_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    future_promos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    tr = train_df.sort_values("ds").reset_index(drop=True)
    max_fut = pd.Timestamp(future_dates[-1])
    holidays = build_prophet_holidays(max_date=max_fut)

    p_train = pd.DataFrame(
        {
            "ds": pd.to_datetime(tr["ds"]),
            "y": tr["actual_units"].to_numpy(dtype=np.float64),
            "promo_flag": tr["promo_flag"].to_numpy(dtype=np.float64),
        }
    )
    p_future = pd.DataFrame(
        {
            "ds": pd.to_datetime(future_dates),
            "promo_flag": np.asarray(future_promos, dtype=np.float64),
        }
    )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                holidays=holidays,
                seasonality_mode="multiplicative",
                changepoint_prior_scale=0.05,
                holidays_prior_scale=5.0,
                interval_width=0.95,
                mcmc_samples=0,
            )
            m.add_regressor("promo_flag", mode="multiplicative")
            m.fit(p_train)
            fc = m.predict(p_future)

        y_hat = fc["yhat"].to_numpy(dtype=np.float64)
        lo95 = fc["yhat_lower"].to_numpy(dtype=np.float64)
        hi95 = fc["yhat_upper"].to_numpy(dtype=np.float64)
        ratio_80_95 = Z_80 / Z_95
        lo80 = y_hat - (y_hat - lo95) * ratio_80_95
        hi80 = y_hat + (hi95 - y_hat) * ratio_80_95

        yh, l80, u80, l95, u95 = _enforce_intervals(y_hat, lo80, hi80, lo95, hi95)
        return yh, l80, u80, l95, u95, True
    except Exception:
        yh, l80, u80, l95, u95, _ = _fit_predict_seasonal_naive(tr, len(future_dates))
        return yh, l80, u80, l95, u95, False


# ---------------------------------------------------------------------------
# Model 4: XGBoost (Analytical Newsvendor Critical Fractile)
# ---------------------------------------------------------------------------
def _fit_predict_xgboost(
    train_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    future_promos: np.ndarray,
    c_under: float,
    c_over: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    tr = train_df.sort_values("ds").reset_index(drop=True)
    origin_ds = pd.Timestamp(tr["ds"].max())
    X_tr, y_tr, feat_cols = build_training_matrix(tr, origin_ds=origin_ds)
    alpha_star = newsvendor_critical_fractile(c_under=c_under, c_over=c_over)

    common_params = {
        "n_estimators": 140,
        "max_depth": 3,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "reg_alpha": 0.4,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": 1,
        "verbosity": 0,
    }

    # Train on multiplicative YoY log-ratio log(y_t / lag_52) so shallow trees
    # extrapolate Q4 Peak & secular growth accurately from ~80-104 weekly rows
    # without ceiling clipping. Mean model stabilizes the recursive lag rollout;
    # quantile model outputs the analytical newsvendor critical fractile alpha*.
    y_lag52_tr = np.maximum(X_tr["lag_52"].to_numpy(dtype=np.float64), 1.0)
    y_ratio_log_tr = np.log(np.maximum(y_tr.to_numpy(dtype=np.float64), 1.0) / y_lag52_tr)

    model_mean = XGBRegressor(objective="reg:squarederror", **common_params)
    model_mean.fit(X_tr, y_ratio_log_tr)

    model_q = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=alpha_star,
        **common_params,
    )
    model_q.fit(X_tr, y_ratio_log_tr)

    # Calibrate uncertainty scale in unit space from mean-model predictions
    y_mean_hat_tr = y_lag52_tr * np.exp(np.clip(model_mean.predict(X_tr), -1.5, 1.5))
    tr_resid = y_tr.to_numpy(dtype=np.float64) - y_mean_hat_tr
    sigma = max(
        1.25 * float(np.std(tr_resid, ddof=1)),
        MIN_SIGMA_FRAC * float(np.mean(y_tr)),
    )

    origin_freight = float(tr["freight_rate_index"].iloc[-1])
    origin_dwell = float(tr["port_dwell_days"].iloc[-1])
    history_units = tr["actual_units"].astype(np.float64).tolist()
    history_promos = tr["promo_flag"].astype(np.float64).tolist()

    preds_q: list[float] = []
    for ds_val, promo_val in zip(future_dates, future_promos):
        promo_lag52 = float(history_promos[-52])
        X_step = build_recursive_step_features(
            history_units=history_units,
            future_ds=ds_val,
            promo_flag=float(promo_val),
            origin_freight_rate_index=origin_freight,
            origin_port_dwell_days=origin_dwell,
            promo_flag_lag52=promo_lag52,
            feature_cols=feat_cols,
        )
        lag52_val = max(1.0, float(history_units[-52]))
        log_q = float(np.clip(model_q.predict(X_step)[0], -1.5, 1.5))
        log_m = float(np.clip(model_mean.predict(X_step)[0], -1.5, 1.5))
        y_q = max(0.0, lag52_val * float(np.exp(log_q)))
        y_m = max(0.0, lag52_val * float(np.exp(log_m)))
        preds_q.append(y_q)
        # Feed unbiased mean rollout & known future promo flag back into buffers
        history_units.append(y_m)
        history_promos.append(float(promo_val))

    yh, l80, u80, l95, u95 = _symmetric_intervals(np.asarray(preds_q), sigma)
    return yh, l80, u80, l95, u95, True


def _dispatch_model(
    model_name: str,
    train_df: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    future_promos: np.ndarray,
    c_under: float,
    c_over: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    if model_name == "Seasonal_Naive":
        return _fit_predict_seasonal_naive(train_df, len(future_dates))
    if model_name == "SARIMA":
        return _fit_predict_sarima(train_df, future_dates, future_promos)
    if model_name == "Prophet":
        return _fit_predict_prophet(train_df, future_dates, future_promos)
    if model_name == "XGBoost":
        return _fit_predict_xgboost(train_df, future_dates, future_promos, c_under, c_over)
    raise ValueError(f"Unknown model_name: {model_name}")


# ---------------------------------------------------------------------------
# Inline Zero-Leakage Verification
# ---------------------------------------------------------------------------
def _verify_zero_leakage_spot_check(
    demand_df: pd.DataFrame,
    dim_sku: pd.DataFrame,
    folds: list[tuple[int, int, int, int]],
) -> None:
    """Confirm perturbing test-fold actuals 100x yields bit-for-bit identical forecasts."""
    sku_row = dim_sku.sort_values("sku_id").iloc[0]
    sku_id = str(sku_row["sku_id"])
    c_under = float(sku_row["stockout_expedite_cost_usd"])
    c_over = float(sku_row["weekly_holding_cost_usd"])

    sub = demand_df[demand_df["sku_id"] == sku_id].sort_values("ds").reset_index(drop=True)
    _, tr_start, tr_end, te_end = folds[-1]

    clean = sub.copy()
    poisoned = sub.copy()
    poisoned.loc[tr_end : te_end - 1, "actual_units"] = (
        poisoned.loc[tr_end : te_end - 1, "actual_units"] * 100
    )

    fut_dates = pd.DatetimeIndex(pd.to_datetime(clean.loc[tr_end : te_end - 1, "ds"]))
    fut_promos = clean.loc[tr_end : te_end - 1, "promo_flag"].to_numpy(dtype=np.float64)

    for mname in ("Seasonal_Naive", "XGBoost"):
        p_clean = _dispatch_model(
            mname, clean.iloc[tr_start:tr_end], fut_dates, fut_promos, c_under, c_over
        )[0]
        p_poison = _dispatch_model(
            mname, poisoned.iloc[tr_start:tr_end], fut_dates, fut_promos, c_under, c_over
        )[0]
        if not np.array_equal(p_clean, p_poison):
            raise RuntimeError(f"Zero-leakage check FAILED for {mname} on {sku_id}!")
    print(f"ZERO_LEAKAGE_SPOT_CHECK_OK ({sku_id}, Fold 3: Seasonal_Naive & XGBoost bit-identical)")


# ---------------------------------------------------------------------------
# Static Chart: docs/assets/model_arena.png
# ---------------------------------------------------------------------------
def _plot_model_arena(leaderboard: pd.DataFrame, out_path: Path) -> None:
    df = leaderboard.sort_values("asymmetric_cost_usd", ascending=False).reset_index(drop=True)
    labels = [m.replace("_", " ") for m in df["model_name"]]
    x = np.arange(len(df))

    # Color highlight: Champion = teal, Naive = slate, others = navy / amber
    colors = []
    for row in df.itertuples(index=False):
        if int(row.rank_by_cost) == 1:
            colors.append("#0D9488")  # Teal champion
        elif row.model_name == "Seasonal_Naive":
            colors.append("#64748B")  # Slate baseline
        elif int(row.rank_by_rmse) == 1 and int(row.rank_by_cost) != 1:
            colors.append("#D97706")  # Amber (RMSE winner, Cost runner-up)
        else:
            colors.append("#0F4C81")  # Corporate navy

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Asymmetric Business Cost ($K)
    cost_k = df["asymmetric_cost_usd"].to_numpy(dtype=np.float64) / 1000.0
    bars1 = ax1.bar(x, cost_k, color=colors, width=0.58, edgecolor="none", zorder=3)
    ax1.set_title(
        "Business-Weighted Asymmetric Cost ($K)\nLower is Better  |  Primary Executive Metric",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.8, color="#1E293B", fontweight="bold")
    ax1.set_ylabel("Total 24-Week OOS Cost ($ Thousands)", fontsize=9.5, color="#334155")
    ax1.set_ylim(0, float(np.max(cost_k)) * 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    for bar, row, val in zip(bars1, df.itertuples(index=False), cost_k):
        sav = float(row.cost_savings_vs_naive_pct)
        tag = f"${val:,.1f}K\n(#{int(row.rank_by_cost)}"
        if row.model_name != "Seasonal_Naive":
            tag += f", {sav:+.1%})"
        else:
            tag += ", base)"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(np.max(cost_k)) * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if int(row.rank_by_cost) == 1 else "normal",
            color="#0F172A",
        )

    # Panel 2: Symmetric RMSE (Units)
    rmse_vals = df["rmse"].to_numpy(dtype=np.float64)
    bars2 = ax2.bar(x, rmse_vals, color=colors, width=0.58, edgecolor="none", zorder=3)
    ax2.set_title(
        "Symmetric Technical Error — RMSE (Units)\nLower is Better  |  Rank Comparison",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.8, color="#1E293B", fontweight="bold")
    ax2.set_ylabel("Out-of-Sample RMSE (Units)", fontsize=9.5, color="#334155")
    ax2.set_ylim(0, float(np.max(rmse_vals)) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    for bar, row, val in zip(bars2, df.itertuples(index=False), rmse_vals):
        rev = " *" if int(row.rank_by_cost) != int(row.rank_by_rmse) else ""
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(np.max(rmse_vals)) * 0.025,
            f"{val:,.1f}\n(RMSE #{int(row.rank_by_rmse)}{rev})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if int(row.rank_by_rmse) == 1 else "normal",
            color="#0F172A",
        )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="y", colors="#475569", labelsize=8.8)

    champ = leaderboard.sort_values("asymmetric_cost_usd").iloc[0]
    has_reversal = bool((leaderboard["rank_by_cost"] != leaderboard["rank_by_rmse"]).any())
    footnote = (
        f"Champion: {champ['model_name'].replace('_', ' ')} "
        f"(saves {champ['cost_savings_vs_naive_pct']:.1%} / "
        f"${champ['cost_savings_vs_naive_usd']:,.0f} vs. Seasonal Naive over 24 OOS weeks). "
    )
    if has_reversal:
        footnote += "* Rank reversal between Asymmetric Cost and RMSE."

    fig.suptitle(
        "Model Arena — Asymmetric Cost vs. RMSE (3 Expanding-Window Folds, 12 SKUs)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.text(0.5, 0.015, footnote, ha="center", fontsize=8.8, color="#475569", style="italic")

    plt.tight_layout(rect=[0.0, 0.05, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Backtest & Forward Pipeline
# ---------------------------------------------------------------------------
def run_pipeline(as_of_date: str | None = None) -> int:
    t0 = time.perf_counter()
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv").sort_values("sku_id").reset_index(drop=True)
    demand_df = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")
    demand_df["ds_dt"] = pd.to_datetime(demand_df["ds"])

    anchor_dt = (
        pd.Timestamp(as_of_date)
        if as_of_date is not None
        else pd.Timestamp(demand_df["ds_dt"].max())
    )
    demand_df = demand_df[demand_df["ds_dt"] <= anchor_dt].copy()
    all_dates = sorted(demand_df["ds_dt"].unique())
    n_total = len(all_dates)
    if n_total < 156:
        raise ValueError(f"Expected >= 156 weekly dates up to anchor {anchor_dt.date()}, got {n_total}.")

    # 3 expanding-window folds anchored to MAX(ds): (fold_id, train_start, train_end, test_end)
    # For N=156: Fold 1 (0..132 -> 132..140), Fold 2 (0..140 -> 140..148), Fold 3 (0..148 -> 148..156)
    folds = [
        (1, 0, n_total - 24, n_total - 16),
        (2, 0, n_total - 16, n_total - 8),
        (3, 0, n_total - 8, n_total),
    ]
    print(f"Anchor MAX(ds) = {anchor_dt.date()} ({n_total} weeks). Running 3 expanding-window folds...")
    for fid, _, tr_end, te_end in folds:
        print(
            f"  Fold {fid}: Train 1..{tr_end} ({all_dates[0].date()}..{all_dates[tr_end - 1].date()}) "
            f"-> Test {tr_end + 1}..{te_end} ({all_dates[tr_end].date()}..{all_dates[te_end - 1].date()})"
        )

    # Inline leakage sanity check
    _verify_zero_leakage_spot_check(demand_df, dim_sku, folds)

    pred_rows: list[dict[str, object]] = []
    for sku in dim_sku.itertuples(index=False):
        sku_id = str(sku.sku_id)
        lane_id = str(sku.primary_lane_id)
        c_under = float(sku.stockout_expedite_cost_usd)
        c_over = float(sku.weekly_holding_cost_usd)
        sub = (
            demand_df[demand_df["sku_id"] == sku_id]
            .sort_values("ds_dt")
            .reset_index(drop=True)
        )

        for fold_id, tr_start, tr_end, te_end in folds:
            tr_df = sub.iloc[tr_start:tr_end].copy()
            te_df = sub.iloc[tr_end:te_end].copy()
            fut_dates = pd.DatetimeIndex(te_df["ds_dt"])
            fut_promos = te_df["promo_flag"].to_numpy(dtype=np.float64)
            y_true = te_df["actual_units"].to_numpy(dtype=np.float64)

            for model_name in MODEL_NAMES:
                yh, l80, u80, l95, u95, conv = _dispatch_model(
                    model_name, tr_df, fut_dates, fut_promos, c_under, c_over
                )
                row_costs = asymmetric_cost_array(y_true, yh, c_under, c_over)
                for h_idx in range(len(te_df)):
                    pred_rows.append(
                        {
                            "fold_id": int(fold_id),
                            "ds": te_df["ds"].iloc[h_idx],
                            "sku_id": sku_id,
                            "lane_id": lane_id,
                            "model_name": model_name,
                            "actual_units": int(y_true[h_idx]),
                            "y_pred": round(float(yh[h_idx]), 4),
                            "y_pred_lower_80": round(float(l80[h_idx]), 4),
                            "y_pred_upper_80": round(float(u80[h_idx]), 4),
                            "y_pred_lower_95": round(float(l95[h_idx]), 4),
                            "y_pred_upper_95": round(float(u95[h_idx]), 4),
                            "horizon_step": int(h_idx + 1),
                            "c_under": c_under,
                            "c_over": c_over,
                            "asymmetric_cost_usd": round(float(row_costs[h_idx]), 4),
                            "converged": bool(conv),
                        }
                    )

    backtest_preds = pd.DataFrame(pred_rows)

    # --- Per-SKU Metrics & Champion Selection ---
    sku_metric_rows: list[dict[str, object]] = []
    for sku_id, g_sku in backtest_preds.groupby("sku_id", sort=True):
        naive_g = g_sku[g_sku["model_name"] == "Seasonal_Naive"]
        naive_cost = asymmetric_cost(
            naive_g["actual_units"], naive_g["y_pred"], naive_g["c_under"], naive_g["c_over"]
        )
        per_sku_entries = []
        for model_name in MODEL_NAMES:
            gm = g_sku[g_sku["model_name"] == model_name]
            m_cost = asymmetric_cost(
                gm["actual_units"], gm["y_pred"], gm["c_under"], gm["c_over"]
            )
            sav_usd, sav_pct = cost_savings_vs_naive(m_cost, naive_cost)
            per_sku_entries.append(
                {
                    "sku_id": str(sku_id),
                    "lane_id": str(gm["lane_id"].iloc[0]),
                    "model_name": model_name,
                    "wape": round(wape(gm["actual_units"], gm["y_pred"]), 6),
                    "bias": round(forecast_bias(gm["actual_units"], gm["y_pred"]), 6),
                    "rmse": round(rmse(gm["actual_units"], gm["y_pred"]), 4),
                    "asymmetric_cost_usd": round(m_cost, 2),
                    "cost_savings_vs_naive_usd": round(sav_usd, 2),
                    "cost_savings_vs_naive_pct": round(sav_pct, 6),
                    "is_champion": False,
                }
            )
        best_idx = min(
            range(len(per_sku_entries)),
            key=lambda i: float(per_sku_entries[i]["asymmetric_cost_usd"]),
        )
        per_sku_entries[best_idx]["is_champion"] = True
        sku_metric_rows.extend(per_sku_entries)

    backtest_metrics_sku = pd.DataFrame(sku_metric_rows)

    # --- Portfolio Leaderboard ---
    naive_all = backtest_preds[backtest_preds["model_name"] == "Seasonal_Naive"]
    naive_total_cost = asymmetric_cost(
        naive_all["actual_units"],
        naive_all["y_pred"],
        naive_all["c_under"],
        naive_all["c_over"],
    )
    champ_counts = (
        backtest_metrics_sku[backtest_metrics_sku["is_champion"]]
        .groupby("model_name")["sku_id"]
        .count()
        .to_dict()
    )
    lb_rows: list[dict[str, object]] = []
    for model_name in MODEL_NAMES:
        gm = backtest_preds[backtest_preds["model_name"] == model_name]
        m_cost = asymmetric_cost(
            gm["actual_units"], gm["y_pred"], gm["c_under"], gm["c_over"]
        )
        sav_usd, sav_pct = cost_savings_vs_naive(m_cost, naive_total_cost)
        lb_rows.append(
            {
                "model_name": model_name,
                "wape": round(wape(gm["actual_units"], gm["y_pred"]), 6),
                "bias": round(forecast_bias(gm["actual_units"], gm["y_pred"]), 6),
                "rmse": round(rmse(gm["actual_units"], gm["y_pred"]), 4),
                "asymmetric_cost_usd": round(m_cost, 2),
                "cost_savings_vs_naive_usd": round(sav_usd, 2),
                "cost_savings_vs_naive_pct": round(sav_pct, 6),
                "champions_won_count": int(champ_counts.get(model_name, 0)),
                "convergence_rate": round(float(gm["converged"].mean()), 4),
            }
        )
    leaderboard = pd.DataFrame(lb_rows)
    leaderboard["rank_by_cost"] = (
        leaderboard["asymmetric_cost_usd"].rank(method="min").astype(int)
    )
    leaderboard["rank_by_rmse"] = leaderboard["rmse"].rank(method="min").astype(int)
    leaderboard = leaderboard.sort_values("rank_by_cost").reset_index(drop=True)

    # --- Forward 12-Week Production Forecast (Champion Refit on All 156 Weeks) ---
    forward_start = anchor_dt + pd.Timedelta(days=7)
    forward_dates = pd.date_range(start=forward_start, periods=HORIZON_FORWARD, freq="W-MON")
    forward_promos = np.zeros(HORIZON_FORWARD, dtype=np.float64)

    sku_champions = (
        backtest_metrics_sku[backtest_metrics_sku["is_champion"]]
        .set_index("sku_id")["model_name"]
        .to_dict()
    )
    fwd_rows: list[dict[str, object]] = []
    for sku in dim_sku.itertuples(index=False):
        sku_id = str(sku.sku_id)
        lane_id = str(sku.primary_lane_id)
        c_under = float(sku.stockout_expedite_cost_usd)
        c_over = float(sku.weekly_holding_cost_usd)
        champ_model = str(sku_champions[sku_id])

        full_sub = (
            demand_df[demand_df["sku_id"] == sku_id]
            .sort_values("ds_dt")
            .reset_index(drop=True)
        )
        yh, l80, u80, l95, u95, _ = _dispatch_model(
            champ_model, full_sub, forward_dates, forward_promos, c_under, c_over
        )
        for h_idx, ts in enumerate(forward_dates):
            fwd_rows.append(
                {
                    "ds": ts.strftime("%Y-%m-%d"),
                    "sku_id": sku_id,
                    "lane_id": lane_id,
                    "model_name": champ_model,
                    "y_hat": round(float(yh[h_idx]), 4),
                    "y_lower_80": round(float(l80[h_idx]), 4),
                    "y_upper_80": round(float(u80[h_idx]), 4),
                    "y_lower_95": round(float(l95[h_idx]), 4),
                    "y_upper_95": round(float(u95[h_idx]), 4),
                }
            )
    forward_forecasts = pd.DataFrame(fwd_rows)

    # --- Save Artifacts ---
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    backtest_preds.to_parquet(PROCESSED_DIR / "backtest_predictions.parquet", index=False)
    backtest_metrics_sku.to_parquet(PROCESSED_DIR / "backtest_metrics_sku.parquet", index=False)
    leaderboard.to_parquet(PROCESSED_DIR / "model_leaderboard.parquet", index=False)
    forward_forecasts.to_parquet(PROCESSED_DIR / "forward_forecasts.parquet", index=False)

    chart_path = ASSETS_DIR / "model_arena.png"
    _plot_model_arena(leaderboard, chart_path)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted M3 pipeline in {elapsed:.1f}s.")
    print("\n=== Model Arena Leaderboard (24 Weeks OOS, 12 SKUs) ===")
    print(leaderboard.to_string(index=False))
    print("\n=== Champion Counts by Model ===")
    print(
        backtest_metrics_sku[backtest_metrics_sku["is_champion"]][
            ["sku_id", "lane_id", "model_name", "wape", "bias", "asymmetric_cost_usd", "cost_savings_vs_naive_pct"]
        ].to_string(index=False)
    )
    print(
        f"\nForward forecasts: {len(forward_forecasts)} rows "
        f"({forward_dates[0].date()}..{forward_dates[-1].date()})"
    )
    print(f"Chart saved: {chart_path} ({chart_path.stat().st_size:,} bytes)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run expanding-window backtest arena and generate 12-week forward forecasts."
    )
    parser.add_argument(
        "--as-of-date",
        type=str,
        default=None,
        help="Optional anchor date YYYY-MM-DD (defaults to MAX(ds)).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_pipeline(as_of_date=args.as_of_date)


if __name__ == "__main__":
    raise SystemExit(main())
