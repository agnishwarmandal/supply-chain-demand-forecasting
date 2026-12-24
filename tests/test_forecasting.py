"""Comprehensive verification suite for the Supply Chain & Freight Forecasting Engine.

Covers determinism, planted signals, zero-leakage CV, single-source-of-truth
metrics, backtest/forward artifact integrity, STL additive identity, stochastic
inventory simulation monotonicity, freight arbitrage, drift classification, and
3-page executive PDF validity.

Strictly read-only with respect to committed ``data/`` and ``reports/`` files;
all generation/rebuild tests write inside pytest's ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import metrics as M
from src.feature_engineering import (
    FEATURE_COLS,
    FORBIDDEN_LEAKAGE_COLS,
    build_training_matrix,
)
from src.generate_data import generate_all, run_planted_signal_audits
from src.inventory_simulator import (
    compute_sku_inventory_policy,
    simulate_sawtooth_12w,
)
from src.train_backtest import _dispatch_model

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PDF_PATH = Path("reports/weekly_drift_report.pdf")


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# 1. Determinism & Data Integrity (Isolated in tmp_path)
# ---------------------------------------------------------------------------
def test_generator_determinism_and_integrity(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    assert generate_all(seed=42, output_dir=d1, audit=False) == 0
    assert generate_all(seed=42, output_dir=d2, audit=False) == 0

    for fname in (
        "dim_sku.csv",
        "dim_trade_lane.csv",
        "fact_freight_rates.csv",
        "fact_weekly_demand.csv",
    ):
        assert _md5(d1 / fname) == _md5(d2 / fname), f"MD5 mismatch on {fname}"

    demand = pd.read_csv(d1 / "fact_weekly_demand.csv", keep_default_na=False)
    freight = pd.read_csv(d1 / "fact_freight_rates.csv")
    assert demand.notna().all().all()
    assert freight.notna().all().all()
    assert pd.api.types.is_integer_dtype(demand["actual_units"])
    assert (demand["actual_units"] > 0).all()
    assert (freight["port_dwell_days"] >= 0).all()
    assert demand["ds"].min() == "2023-01-09"
    assert demand["ds"].max() == "2025-12-29"
    assert demand["ds"].nunique() == 156
    assert (pd.to_datetime(demand["ds"]).dt.dayofweek == 0).all()


# ---------------------------------------------------------------------------
# 2. All 6 Planted Business Signals
# ---------------------------------------------------------------------------
def test_planted_signal_audits_pass() -> None:
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv")
    dim_lane = pd.read_csv(RAW_DIR / "dim_trade_lane.csv")
    fact_freight = pd.read_csv(RAW_DIR / "fact_freight_rates.csv")
    fact_demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv", keep_default_na=False)

    passed, results = run_planted_signal_audits(
        dim_sku, dim_lane, fact_freight, fact_demand
    )
    assert len(results) == 6
    assert passed, f"Failed signals: {[r for r in results if r['Status'] != 'PASS']}"


# ---------------------------------------------------------------------------
# 3. Zero-Leakage Feature Engineering & Recursive CV Test
# ---------------------------------------------------------------------------
def test_feature_allowlist_excludes_leakage_columns() -> None:
    overlap = FORBIDDEN_LEAKAGE_COLS.intersection(FEATURE_COLS)
    assert not overlap, f"Forbidden leakage columns in FEATURE_COLS: {sorted(overlap)}"
    assert "drift_target_flag" not in FEATURE_COLS
    assert "actual_units" not in FEATURE_COLS
    assert "freight_rate_index" not in FEATURE_COLS
    assert "port_dwell_days" not in FEATURE_COLS
    assert "effective_lead_time_days" not in FEATURE_COLS


def test_zero_leakage_on_perturbed_test_fold() -> None:
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv").sort_values("sku_id")
    demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")
    sku_row = dim_sku.iloc[0]
    sku_id = str(sku_row["sku_id"])
    c_under = float(sku_row["stockout_expedite_cost_usd"])
    c_over = float(sku_row["weekly_holding_cost_usd"])

    sub = demand[demand["sku_id"] == sku_id].sort_values("ds").reset_index(drop=True)
    tr_end = len(sub) - 8
    origin_ds = pd.Timestamp(sub.loc[tr_end - 1, "ds"])

    clean = sub.copy()
    poisoned = sub.copy()
    poisoned.loc[tr_end:, "actual_units"] = poisoned.loc[tr_end:, "actual_units"] * 100

    # Training matrices up to origin_ds must be bit-identical
    Xc, yc, _ = build_training_matrix(clean.iloc[:tr_end], origin_ds=origin_ds)
    Xp, yp, _ = build_training_matrix(poisoned.iloc[:tr_end], origin_ds=origin_ds)
    pd.testing.assert_frame_equal(Xc, Xp)
    pd.testing.assert_series_equal(yc, yp)

    fut_dates = pd.DatetimeIndex(pd.to_datetime(clean.loc[tr_end:, "ds"]))
    fut_promos = clean.loc[tr_end:, "promo_flag"].to_numpy(dtype=np.float64)

    for model_name in ("Seasonal_Naive", "XGBoost"):
        p_clean = _dispatch_model(
            model_name, clean.iloc[:tr_end], fut_dates, fut_promos, c_under, c_over
        )[0]
        p_poison = _dispatch_model(
            model_name, poisoned.iloc[:tr_end], fut_dates, fut_promos, c_under, c_over
        )[0]
        assert np.array_equal(p_clean, p_poison), f"Leakage detected for {model_name}"

    # Temporal guard must raise when future rows are passed past origin_ds
    with pytest.raises(ValueError, match="Temporal leakage"):
        build_training_matrix(clean, origin_ds=origin_ds)


# ---------------------------------------------------------------------------
# 4. Single-Source-of-Truth Metrics & Edge Cases
# ---------------------------------------------------------------------------
def test_metrics_exact_formulas_and_edge_cases() -> None:
    assert M.FEU_USABLE_CBM == 67.0

    # WAPE & zero-denominator guard
    assert M.wape([100, 100], [90, 110]) == pytest.approx(0.10)
    assert math.isnan(M.wape([0, 0], [1, 2]))

    # Forecast Bias sign convention
    assert M.forecast_bias([100, 100], [110, 110]) == pytest.approx(0.10)
    assert M.forecast_bias([100, 100], [90, 90]) == pytest.approx(-0.10)
    assert math.isnan(M.forecast_bias([0, 0], [1, 1]))

    # RMSE
    assert M.rmse([0, 3], [0, 7]) == pytest.approx(math.sqrt(8.0))

    # Asymmetric Cost & Newsvendor critical fractile
    assert M.asymmetric_cost([100, 100], [80, 110], 3.5, 1.0) == pytest.approx(80.0)
    assert M.newsvendor_critical_fractile(3.5, 1.0) == pytest.approx(3.5 / 4.5)
    assert M.cost_savings_vs_naive(75.0, 100.0) == (25.0, 0.25)
    assert math.isnan(M.cost_savings_vs_naive(10.0, 0.0)[1])

    # Stochastic SS unit conversion (days / 7.0)
    ss = M.stochastic_safety_stock(100.0, 20.0, 14.0, 3.5, 0.95)
    expected_var = (2.0 * (20.0 ** 2)) + ((100.0 ** 2) * (0.5 ** 2))
    assert ss == pytest.approx(1.6448536269514722 * math.sqrt(expected_var), rel=1e-6)

    # ROP & ceiling
    rop_exact, rop_ceil = M.reorder_point(100.0, 14.0, ss)
    assert rop_exact == pytest.approx(200.0 + ss)
    assert rop_exact >= ss
    assert rop_ceil == math.ceil(rop_exact)

    # EOQ with 52-week annualization
    assert M.eoq(100.0, 200.0, 2.0) == pytest.approx(math.sqrt(20000.0))

    # Demurrage & Total Landed Cost
    assert M.demurrage_per_feu(5.0, 5.0, 250.0) == 0.0
    assert M.demurrage_per_feu(3.0, 5.0, 250.0) == 0.0
    assert M.demurrage_per_feu(8.0, 5.0, 250.0) == pytest.approx(750.0)
    assert M.total_landed_cost_per_unit(50.0, 5.0, 0.10, 2.0, 14.0, 1.5) == pytest.approx(65.0)

    # PSI bounds, identical=0, shifted>0.25, zero-bin smoothing
    arr = np.arange(100, dtype=np.float64)
    assert M.compute_psi(arr, arr) == pytest.approx(0.0, abs=1e-12)
    assert M.compute_psi(arr, arr + 60.0) > 0.25
    assert M.classify_psi(0.05) == "STABLE"
    assert M.classify_psi(0.15) == "MODERATE"
    assert M.classify_psi(0.30) == "SIGNIFICANT_DRIFT"


# ---------------------------------------------------------------------------
# 5. Backtest & Forward Forecast Artifact Integrity
# ---------------------------------------------------------------------------
def test_backtest_and_forward_artifacts() -> None:
    lb = pd.read_parquet(PROCESSED_DIR / "model_leaderboard.parquet")
    bt_sku = pd.read_parquet(PROCESSED_DIR / "backtest_metrics_sku.parquet")
    bp = pd.read_parquet(PROCESSED_DIR / "backtest_predictions.parquet")
    ff = pd.read_parquet(PROCESSED_DIR / "forward_forecasts.parquet")

    assert len(lb) == 4
    assert float(lb["cost_savings_vs_naive_pct"].max()) >= 0.15
    assert bool((lb["rank_by_cost"] != lb["rank_by_rmse"]).any())

    assert len(bp) == 12 * 24 * 4
    assert bp["y_pred"].notna().all() and (bp["y_pred"] >= 0.0).all()
    assert (bp["y_pred_lower_95"] <= bp["y_pred_lower_80"]).all()
    assert (bp["y_pred_lower_80"] <= bp["y_pred"]).all()
    assert (bp["y_pred"] <= bp["y_pred_upper_80"]).all()
    assert (bp["y_pred_upper_80"] <= bp["y_pred_upper_95"]).all()

    assert len(ff) == 144
    assert ff["y_hat"].notna().all() and (ff["y_hat"] >= 0.0).all()
    assert ff["ds"].min() == "2026-01-05"
    assert ff["ds"].max() == "2026-03-23"
    assert (ff["y_lower_95"] <= ff["y_lower_80"]).all()
    assert (ff["y_lower_80"] <= ff["y_hat"]).all()
    assert (ff["y_hat"] <= ff["y_upper_80"]).all()
    assert (ff["y_upper_80"] <= ff["y_upper_95"]).all()

    champ_map = bt_sku[bt_sku["is_champion"]].set_index("sku_id")["model_name"].to_dict()
    assert (ff["model_name"] == ff["sku_id"].map(champ_map)).all()


# ---------------------------------------------------------------------------
# 6. STL Decomposition & Inventory Simulator Monotonicity
# ---------------------------------------------------------------------------
def test_stl_additive_identity_and_shocks() -> None:
    stl = pd.read_parquet(PROCESSED_DIR / "stl_decomposition.parquet")
    assert len(stl) == 13 * 156
    assert stl["sku_id"].nunique() == 13
    assert stl.notna().all().all()
    assert (stl["holiday_event"] != "nan").all()
    assert np.allclose(
        stl["observed"], stl["trend"] + stl["seasonal"] + stl["residual"], atol=1e-5
    )
    assert int(stl["is_shock"].sum()) > 0
    assert stl["modified_z"].abs().max() < 15.0


def test_inventory_simulator_lead_time_shock_monotonic() -> None:
    base_pol = compute_sku_inventory_policy(200, 40, 18, 3, 0.95, 100, 2, 800, 7)
    shock_pol = compute_sku_inventory_policy(200, 40, 32, 3, 0.95, 100, 2, 800, 7)
    assert shock_pol["rop_units_ceil"] > base_pol["rop_units_ceil"]
    assert shock_pol["safety_stock_units"] > base_pol["safety_stock_units"]

    sim0 = simulate_sawtooth_12w(
        [200] * 12,
        initial_on_hand=600,
        rop_units=base_pol["rop_units_ceil"],
        eoq_units=base_pol["eoq_units"],
        avg_lt_days=18,
        sigma_lt_days=3,
        lt_shock_days=0.0,
        safety_stock_units=base_pol["safety_stock_units"],
    )
    sim14 = simulate_sawtooth_12w(
        [200] * 12,
        initial_on_hand=600,
        rop_units=base_pol["rop_units_ceil"],
        eoq_units=base_pol["eoq_units"],
        avg_lt_days=18,
        sigma_lt_days=3,
        lt_shock_days=14.0,
        safety_stock_units=base_pol["safety_stock_units"],
    )
    assert len(sim0) == 12 and len(sim14) == 12
    assert float(sim14["stockout_units"].sum()) >= float(sim0["stockout_units"].sum())
    assert float(sim14["stockout_units"].sum()) > 0.0


# ---------------------------------------------------------------------------
# 7. Freight Arbitrage, Drift Monitor & 3-Page PDF Smoke Test
# ---------------------------------------------------------------------------
def test_freight_arbitrage_drift_and_pdf() -> None:
    fa = pd.read_parquet(PROCESSED_DIR / "freight_arbitrage.parquet")
    ls = pd.read_parquet(PROCESSED_DIR / "freight_lane_summary.parquet")
    assert len(ls) == 6
    assert len(fa) == 12 * 156
    assert (fa["demurrage_usd_per_feu"] >= 0.0).all()
    q3_air = fa[
        (fa["iso_year"] == 2025)
        & (fa["iso_week"].between(28, 36))
        & (fa["recommended_mode"] == "AIR_BRIDGE")
    ]
    assert len(q3_air) > 0

    dr = pd.read_parquet(PROCESSED_DIR / "drift_report.parquet")
    ds = json.loads((PROCESSED_DIR / "drift_summary.json").read_text(encoding="utf-8"))
    assert len(dr) == 12
    retrain = sorted(dr[dr["drift_status"] == "RETRAIN_RECOMMENDED"]["sku_id"].tolist())
    assert retrain == ["SKU-01", "SKU-02", "SKU-09"]
    assert ds["cohort_psi_10bin_drift_skus"] > 0.25
    assert ds["cohort_psi_10bin_stable_skus"] < 0.15

    assert PDF_PATH.exists()
    raw = PDF_PATH.read_bytes()
    assert raw.startswith(b"%PDF")
    assert len(raw) > 30_000
    pages = len(re.findall(rb"/Type\s*/Page(?!s)\b", raw))
    assert pages == 3
