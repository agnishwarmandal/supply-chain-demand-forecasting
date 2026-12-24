"""Leakage-free feature engineering for weekly SKU demand forecasting.

Strictly separates known-in-advance calendar/holiday/promo features from
historical demand lags, rolling statistics, and origin-snapshot freight/dwell
features. Future actuals and contemporaneous freight/dwell metrics are NEVER
included in ``FEATURE_COLS`` or accepted by recursive inference helpers.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from src.generate_data import (
    CNY_DATES,
    GOLDEN_WEEK_DATES,
    PRE_CNY_DATES,
    START_DATE,
)

# ---------------------------------------------------------------------------
# Calendar Constants (2023-2025 Historical + 2026 Forward Horizon)
# ---------------------------------------------------------------------------
GLOBAL_START_TS: Final[pd.Timestamp] = pd.Timestamp(START_DATE)

# 2026 Chinese New Year falls on Tuesday, 2026-02-17
FORWARD_PRE_CNY_DATES: Final[frozenset[str]] = frozenset({"2026-02-02", "2026-02-09"})
FORWARD_CNY_DATES: Final[frozenset[str]] = frozenset({"2026-02-16", "2026-02-23"})

ALL_PRE_CNY_DATES: Final[frozenset[str]] = PRE_CNY_DATES | FORWARD_PRE_CNY_DATES
ALL_CNY_DATES: Final[frozenset[str]] = CNY_DATES | FORWARD_CNY_DATES
ALL_GOLDEN_WEEK_DATES: Final[frozenset[str]] = GOLDEN_WEEK_DATES | frozenset({"2026-09-28"})

# ---------------------------------------------------------------------------
# Explicit Zero-Leakage Feature Allowlist
# ---------------------------------------------------------------------------
CALENDAR_FEATURE_COLS: Final[list[str]] = [
    "iso_week",
    "month",
    "quarter",
    "week_sin_1",
    "week_cos_1",
    "week_sin_2",
    "week_cos_2",
    "week_sin_3",
    "week_cos_3",
    "is_pre_cny",
    "is_cny",
    "is_golden_week",
    "is_q4_peak",
    "trend_idx",
    "promo_flag",
]

LAG_AND_ORIGIN_FEATURE_COLS: Final[list[str]] = [
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "lag_13",
    "lag_52",
    "promo_flag_lag52",
    "roll_mean_4w",
    "roll_std_4w",
    "roll_mean_12w",
    "freight_rate_index_lag1",
    "port_dwell_days_lag1",
]

FEATURE_COLS: Final[list[str]] = CALENDAR_FEATURE_COLS + LAG_AND_ORIGIN_FEATURE_COLS

SARIMA_EXOG_COLS: Final[list[str]] = [
    "week_sin_1",
    "week_cos_1",
    "week_sin_2",
    "week_cos_2",
    "promo_flag",
    "is_pre_cny",
    "is_cny",
    "is_golden_week",
    "is_q4_peak",
    "freight_rate_index_lag1",
]

FORBIDDEN_LEAKAGE_COLS: Final[frozenset[str]] = frozenset(
    {
        "actual_units",
        "freight_rate_index",
        "port_dwell_days",
        "effective_lead_time_days",
        "drift_target_flag",
    }
)

assert FORBIDDEN_LEAKAGE_COLS.isdisjoint(FEATURE_COLS), (
    "Leakage violation detected in FEATURE_COLS!"
)


def classify_holiday_any_year(ts: pd.Timestamp) -> str:
    """Assign canonical holiday_event across historical and 2026 forward dates."""
    key = ts.strftime("%Y-%m-%d")
    if key in ALL_CNY_DATES:
        return "CNY"
    if key in ALL_PRE_CNY_DATES:
        return "Pre_CNY"
    if key in ALL_GOLDEN_WEEK_DATES:
        return "Golden_Week"
    iso_week = int(ts.isocalendar().week)
    if 41 <= iso_week <= 50:
        return "Q4_Peak"
    return "None"


def build_prophet_holidays(max_date: pd.Timestamp) -> pd.DataFrame:
    """Construct Prophet holiday DataFrame covering 2023 through ``max_date``."""
    dates = pd.date_range(start=GLOBAL_START_TS, end=max_date, freq="W-MON")
    rows: list[dict[str, object]] = []
    for ts in dates:
        event = classify_holiday_any_year(ts)
        if event != "None":
            rows.append(
                {
                    "holiday": event,
                    "ds": ts,
                    "lower_window": 0,
                    "upper_window": 0,
                }
            )
    return pd.DataFrame(rows)


def build_calendar_features(
    ds_series: pd.Series,
    promo_flags: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute known-in-advance calendar, Fourier, holiday, and promo features."""
    ds_dt = pd.to_datetime(ds_series)
    iso_week = ds_dt.dt.isocalendar().week.astype(int)
    trend_idx = ((ds_dt - GLOBAL_START_TS).dt.days // 7).astype(int)
    holiday = ds_dt.apply(classify_holiday_any_year)

    angle = 2.0 * np.pi * iso_week / 52.0
    out = pd.DataFrame(
        {
            "iso_week": iso_week.to_numpy(dtype=np.float64),
            "month": ds_dt.dt.month.to_numpy(dtype=np.float64),
            "quarter": ds_dt.dt.quarter.to_numpy(dtype=np.float64),
            "week_sin_1": np.sin(angle).to_numpy(dtype=np.float64),
            "week_cos_1": np.cos(angle).to_numpy(dtype=np.float64),
            "week_sin_2": np.sin(2.0 * angle).to_numpy(dtype=np.float64),
            "week_cos_2": np.cos(2.0 * angle).to_numpy(dtype=np.float64),
            "week_sin_3": np.sin(3.0 * angle).to_numpy(dtype=np.float64),
            "week_cos_3": np.cos(3.0 * angle).to_numpy(dtype=np.float64),
            "is_pre_cny": (holiday == "Pre_CNY").to_numpy(dtype=np.float64),
            "is_cny": (holiday == "CNY").to_numpy(dtype=np.float64),
            "is_golden_week": (holiday == "Golden_Week").to_numpy(dtype=np.float64),
            "is_q4_peak": iso_week.between(40, 50).to_numpy(dtype=np.float64),
            "trend_idx": trend_idx.to_numpy(dtype=np.float64),
            "promo_flag": (
                np.zeros(len(ds_dt), dtype=np.float64)
                if promo_flags is None
                else promo_flags.to_numpy(dtype=np.float64)
            ),
        },
        index=ds_series.index,
    )
    return out[CALENDAR_FEATURE_COLS]


def build_training_matrix(
    df_train: pd.DataFrame,
    origin_ds: pd.Timestamp | None = None,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Build a strictly leakage-free supervised training matrix from historical rows.

    All lag and rolling demand features use ``.shift(1)`` or greater so each
    training row observes ONLY information strictly prior to its own week ``ds``.
    """
    cols = list(FEATURE_COLS if feature_cols is None else feature_cols)
    if not FORBIDDEN_LEAKAGE_COLS.isdisjoint(cols):
        bad = sorted(FORBIDDEN_LEAKAGE_COLS.intersection(cols))
        raise ValueError(f"Leakage columns forbidden in feature matrix: {bad}")

    work = df_train.copy()
    work["ds_dt"] = pd.to_datetime(work["ds"])
    if origin_ds is not None:
        max_dt = work["ds_dt"].max()
        if max_dt > pd.Timestamp(origin_ds):
            raise ValueError(
                f"Temporal leakage detected: df_train max ds ({max_dt.date()}) > "
                f"origin_ds ({pd.Timestamp(origin_ds).date()})."
            )

    work = work.sort_values(["sku_id", "ds_dt"]).reset_index(drop=True)
    cal = build_calendar_features(work["ds_dt"], promo_flags=work["promo_flag"])

    grp_units = work.groupby("sku_id")["actual_units"]
    lag_df = pd.DataFrame(index=work.index)
    for k in (1, 2, 4, 8, 13, 52):
        lag_df[f"lag_{k}"] = grp_units.shift(k).astype(np.float64)
    lag_df["promo_flag_lag52"] = (
        work.groupby("sku_id")["promo_flag"].shift(52).astype(np.float64)
    )

    shifted_units = grp_units.shift(1)
    lag_df["roll_mean_4w"] = (
        shifted_units.groupby(work["sku_id"])
        .transform(lambda s: s.rolling(4, min_periods=4).mean())
        .astype(np.float64)
    )
    lag_df["roll_std_4w"] = (
        shifted_units.groupby(work["sku_id"])
        .transform(lambda s: s.rolling(4, min_periods=4).std(ddof=0))
        .astype(np.float64)
    )
    lag_df["roll_mean_12w"] = (
        shifted_units.groupby(work["sku_id"])
        .transform(lambda s: s.rolling(12, min_periods=12).mean())
        .astype(np.float64)
    )
    lag_df["freight_rate_index_lag1"] = (
        work.groupby("sku_id")["freight_rate_index"].shift(1).astype(np.float64)
    )
    lag_df["port_dwell_days_lag1"] = (
        work.groupby("sku_id")["port_dwell_days"].shift(1).astype(np.float64)
    )

    full = pd.concat([cal, lag_df], axis=1)
    valid_mask = full[cols].notna().all(axis=1)
    X = full.loc[valid_mask, cols].reset_index(drop=True)
    y = work.loc[valid_mask, "actual_units"].astype(np.float64).reset_index(drop=True)
    return X, y, cols


def build_origin_snapshot_features(
    df_history: pd.DataFrame,
    origin_ds: pd.Timestamp,
    sku_id: str,
) -> dict[str, float]:
    """Extract origin-date freight & port-dwell snapshot strictly using ``ds <= origin_ds``."""
    hist = df_history.copy()
    hist["ds_dt"] = pd.to_datetime(hist["ds"])
    sub = hist[(hist["sku_id"] == sku_id) & (hist["ds_dt"] <= pd.Timestamp(origin_ds))]
    sub = sub.sort_values("ds_dt")
    if sub.empty:
        raise ValueError(f"No history available for {sku_id} on or before {origin_ds}.")
    last_row = sub.iloc[-1]
    return {
        "freight_rate_index_lag1": float(last_row["freight_rate_index"]),
        "port_dwell_days_lag1": float(last_row["port_dwell_days"]),
    }


def build_recursive_step_features(
    history_units: list[float] | np.ndarray,
    future_ds: pd.Timestamp | str,
    promo_flag: int | float,
    origin_freight_rate_index: float,
    origin_port_dwell_days: float,
    promo_flag_lag52: int | float = 0.0,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame for recursive step-ahead inference.

    Accepts ONLY past demand values (observed up to ``origin_ds`` plus prior
    model predictions ``y_hat``), known-in-advance calendar/promo attributes,
    and carried-forward ``origin_ds`` freight/dwell snapshots.
    """
    cols = list(FEATURE_COLS if feature_cols is None else feature_cols)
    hist = np.asarray(history_units, dtype=np.float64)
    if hist.size < 52:
        raise ValueError(f"Need >= 52 historical observations for lag_52, got {hist.size}.")

    cal = build_calendar_features(
        pd.Series([pd.Timestamp(future_ds)]),
        promo_flags=pd.Series([float(promo_flag)]),
    ).iloc[0]

    row: dict[str, float] = {c: float(cal[c]) for c in CALENDAR_FEATURE_COLS}
    for k in (1, 2, 4, 8, 13, 52):
        row[f"lag_{k}"] = float(hist[-k])
    row["promo_flag_lag52"] = float(promo_flag_lag52)

    row["roll_mean_4w"] = float(np.mean(hist[-4:]))
    row["roll_std_4w"] = float(np.std(hist[-4:], ddof=0))
    row["roll_mean_12w"] = float(np.mean(hist[-12:]))
    row["freight_rate_index_lag1"] = float(origin_freight_rate_index)
    row["port_dwell_days_lag1"] = float(origin_port_dwell_days)

    return pd.DataFrame([[row[c] for c in cols]], columns=cols)


def build_sarima_exog_pair(
    df_train: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    future_promos: np.ndarray,
    origin_freight_rate_index: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct aligned train and future exogenous matrices for harmonic SARIMAX."""
    tr = df_train.copy()
    tr["ds_dt"] = pd.to_datetime(tr["ds"])
    tr = tr.sort_values("ds_dt").reset_index(drop=True)

    cal_tr = build_calendar_features(tr["ds_dt"], promo_flags=tr["promo_flag"])
    freight_lag1_tr = (
        tr["freight_rate_index"].shift(1).bfill().to_numpy(dtype=np.float64)
    )
    exog_tr = cal_tr[
        [c for c in SARIMA_EXOG_COLS if c != "freight_rate_index_lag1"]
    ].copy()
    exog_tr["freight_rate_index_lag1"] = freight_lag1_tr

    cal_fut = build_calendar_features(
        pd.Series(future_dates),
        promo_flags=pd.Series(future_promos, dtype=np.float64),
    )
    exog_fut = cal_fut[
        [c for c in SARIMA_EXOG_COLS if c != "freight_rate_index_lag1"]
    ].copy()
    exog_fut["freight_rate_index_lag1"] = float(origin_freight_rate_index)

    return exog_tr[SARIMA_EXOG_COLS], exog_fut[SARIMA_EXOG_COLS]
