"""Deterministic synthetic supply chain & EXIM freight data generator.

Generates 4 raw CSV tables anchored to Option A (156 exact Mondays from
2023-01-09 through 2025-12-29) for Meridian Global Freight & Supply Co.:
  - dim_sku.csv (12 SKUs across 4 categories)
  - dim_trade_lane.csv (6 international ocean/air trade lanes)
  - fact_freight_rates.csv (936 rows: 6 lanes x 156 weeks)
  - fact_weekly_demand.csv (1,872 rows: 12 SKUs x 156 weeks)

Usage:
    python -m src.generate_data --seed 42 --output-dir data/raw --audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src.metrics import (
    FEU_USABLE_CBM,
    PSI_MODERATE_MAX,
    compute_psi,
    demurrage_per_feu,
)

# ---------------------------------------------------------------------------
# Horizon & Signal Constants (Strictly Anchored — Never Uses date.today())
# ---------------------------------------------------------------------------
START_DATE: Final[str] = "2023-01-09"
N_WEEKS: Final[int] = 156
EXPECTED_END_DATE: Final[str] = "2025-12-29"

EXPECTED_COUNTS: Final[dict[str, int]] = {
    "dim_sku": 12,
    "dim_trade_lane": 6,
    "fact_freight_rates": 6 * N_WEEKS,  # 936
    "fact_weekly_demand": 12 * N_WEEKS,  # 1,872
}

CHINA_ORIGIN_LANES: Final[frozenset[str]] = frozenset({"LANE-01", "LANE-03"})
Q3_SHOCK_LANES: Final[frozenset[str]] = frozenset({"LANE-01", "LANE-02"})
Q3_SHOCK_YEAR: Final[int] = 2025
Q3_SHOCK_WEEKS: Final[range] = range(28, 37)  # ISO weeks 28..36 inclusive
Q4_PEAK_WEEKS: Final[range] = range(40, 51)  # ISO weeks 40..50 inclusive
DRIFT_TAIL_WEEKS: Final[int] = 8  # Final 8 weeks: 2025-11-10..2025-12-29
DRIFT_BASELINE_WEEKS: Final[int] = 44  # Prior 44 weeks: weeks 105..148

# Exact Monday calendar mappings for Pre-CNY, CNY, and Golden Week (2023-2025)
PRE_CNY_DATES: Final[frozenset[str]] = frozenset(
    {
        "2023-01-09",
        "2023-01-16",
        "2024-01-22",
        "2024-01-29",
        "2025-01-13",
        "2025-01-20",
    }
)
CNY_DATES: Final[frozenset[str]] = frozenset(
    {
        "2023-01-23",
        "2023-01-30",
        "2024-02-05",
        "2024-02-12",
        "2025-01-27",
        "2025-02-03",
    }
)
GOLDEN_WEEK_DATES: Final[frozenset[str]] = frozenset(
    {
        "2023-10-02",
        "2024-09-30",
        "2025-09-29",
    }
)


def _build_date_spine() -> pd.DatetimeIndex:
    """Return the exact 156-Monday spine from 2023-01-09 through 2025-12-29."""
    dates = pd.date_range(start=START_DATE, periods=N_WEEKS, freq="W-MON")
    if dates[-1].strftime("%Y-%m-%d") != EXPECTED_END_DATE:
        raise RuntimeError(
            f"Calendar mismatch: expected end {EXPECTED_END_DATE}, got {dates[-1].date()}"
        )
    return dates


def _classify_holiday(ts: pd.Timestamp) -> str:
    """Assign a single canonical holiday_event label for Monday week-start."""
    key = ts.strftime("%Y-%m-%d")
    if key in CNY_DATES:
        return "CNY"
    if key in PRE_CNY_DATES:
        return "Pre_CNY"
    if key in GOLDEN_WEEK_DATES:
        return "Golden_Week"
    iso_week = int(ts.isocalendar().week)
    if 41 <= iso_week <= 50:
        return "Q4_Peak"
    return "None"


def build_dim_trade_lane() -> pd.DataFrame:
    """Construct the 6 EXIM trade lanes specified in docs/PROJECT_SPEC.md."""
    rows = [
        {
            "lane_id": "LANE-01",
            "origin_port": "Shanghai (CNSHA)",
            "destination_port": "Los Angeles (USLAX)",
            "region_pair": "Asia <-> US West",
            "base_ocean_transit_days": 18,
            "base_air_transit_days": 4,
            "free_demurrage_days": 5,
            "daily_demurrage_usd_per_feu": 275.0,
            "customs_duty_pct": 0.075,
            "base_ocean_feu_usd": 3200.0,
            "base_air_usd_per_kg": 4.60,
        },
        {
            "lane_id": "LANE-02",
            "origin_port": "Nhava Sheva (INNSA)",
            "destination_port": "Rotterdam (NLRTM)",
            "region_pair": "India <-> EU",
            "base_ocean_transit_days": 24,
            "base_air_transit_days": 4,
            "free_demurrage_days": 6,
            "daily_demurrage_usd_per_feu": 240.0,
            "customs_duty_pct": 0.065,
            "base_ocean_feu_usd": 2850.0,
            "base_air_usd_per_kg": 4.10,
        },
        {
            "lane_id": "LANE-03",
            "origin_port": "Shenzhen (CNSZX)",
            "destination_port": "Savannah (USSAV)",
            "region_pair": "Asia <-> US East",
            "base_ocean_transit_days": 28,
            "base_air_transit_days": 5,
            "free_demurrage_days": 5,
            "daily_demurrage_usd_per_feu": 260.0,
            "customs_duty_pct": 0.080,
            "base_ocean_feu_usd": 3750.0,
            "base_air_usd_per_kg": 5.10,
        },
        {
            "lane_id": "LANE-04",
            "origin_port": "Kolkata/Haldia (INCCU)",
            "destination_port": "Singapore (SGSIN)",
            "region_pair": "India <-> SEA",
            "base_ocean_transit_days": 7,
            "base_air_transit_days": 2,
            "free_demurrage_days": 4,
            "daily_demurrage_usd_per_feu": 160.0,
            "customs_duty_pct": 0.030,
            "base_ocean_feu_usd": 1150.0,
            "base_air_usd_per_kg": 2.10,
        },
        {
            "lane_id": "LANE-05",
            "origin_port": "Hamburg (DEHAM)",
            "destination_port": "New York (USNYC)",
            "region_pair": "EU <-> US East",
            "base_ocean_transit_days": 14,
            "base_air_transit_days": 3,
            "free_demurrage_days": 5,
            "daily_demurrage_usd_per_feu": 220.0,
            "customs_duty_pct": 0.045,
            "base_ocean_feu_usd": 2450.0,
            "base_air_usd_per_kg": 3.85,
        },
        {
            "lane_id": "LANE-06",
            "origin_port": "Busan (KRPUS)",
            "destination_port": "Long Beach (USLGB)",
            "region_pair": "Asia <-> US West",
            "base_ocean_transit_days": 16,
            "base_air_transit_days": 4,
            "free_demurrage_days": 5,
            "daily_demurrage_usd_per_feu": 250.0,
            "customs_duty_pct": 0.055,
            "base_ocean_feu_usd": 2950.0,
            "base_air_usd_per_kg": 4.35,
        },
    ]
    return pd.DataFrame(rows)


def build_dim_sku() -> pd.DataFrame:
    """Construct 12 SKUs across 4 categories (3 SKUs each, 2 SKUs per lane)."""
    raw = [
        # Industrial Electronics (high value, low weight -> prime Air-Bridge targets)
        ("SKU-01", "Servo Motor Controller", "Industrial Electronics", 185.0, 340.0, 1.40, 1800, 12.48, 3.20, 850.0, "LANE-01", True),
        ("SKU-02", "Industrial IoT Gateway", "Industrial Electronics", 220.0, 410.0, 0.90, 2400, 15.20, 3.80, 920.0, "LANE-02", True),
        ("SKU-03", "PLC Power Supply Module", "Industrial Electronics", 145.0, 265.0, 1.80, 1600, 9.36, 2.60, 780.0, "LANE-06", False),
        # Apparel & Textiles
        ("SKU-04", "Technical Fleece Jacket", "Apparel & Textiles", 28.0, 74.0, 0.65, 4200, 2.40, 0.75, 620.0, "LANE-03", False),
        ("SKU-05", "Organic Cotton Workshirt", "Apparel & Textiles", 19.0, 48.0, 0.40, 6000, 1.66, 0.52, 540.0, "LANE-02", False),
        ("SKU-06", "Waterproof Cargo Pant", "Apparel & Textiles", 24.0, 62.0, 0.55, 4800, 2.15, 0.65, 580.0, "LANE-04", False),
        # Home & Kitchen Hardware
        ("SKU-07", "Brushed Steel Faucet Set", "Home & Kitchen Hardware", 64.0, 138.0, 2.60, 1200, 4.79, 1.45, 700.0, "LANE-01", False),
        ("SKU-08", "Soft-Close Hinge Kit", "Home & Kitchen Hardware", 14.0, 36.0, 0.80, 5200, 1.22, 0.38, 490.0, "LANE-03", False),
        ("SKU-09", "Smart Thermostatic Valve", "Home & Kitchen Hardware", 92.0, 195.0, 1.10, 2200, 7.41, 1.95, 810.0, "LANE-05", True),
        # Cold-Chain Packaging
        ("SKU-10", "Phase-Change Gel Pack 48h", "Cold-Chain Packaging", 11.0, 29.0, 1.20, 5000, 1.26, 0.34, 460.0, "LANE-04", False),
        ("SKU-11", "Insulated Biopharma Tote", "Cold-Chain Packaging", 78.0, 162.0, 2.40, 1100, 7.00, 1.75, 760.0, "LANE-05", False),
        ("SKU-12", "Vacuum Thermal Liner Box", "Cold-Chain Packaging", 46.0, 104.0, 1.50, 1900, 4.29, 1.10, 640.0, "LANE-06", False),
    ]
    cols = [
        "sku_id",
        "sku_name",
        "category",
        "unit_cost_usd",
        "unit_selling_price_usd",
        "unit_weight_kg",
        "units_per_feu",
        "stockout_expedite_cost_usd",
        "weekly_holding_cost_usd",
        "ordering_cost_usd",
        "primary_lane_id",
        "drift_target_flag",
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["unit_cbm"] = (FEU_USABLE_CBM / df["units_per_feu"]).round(4)
    # Place unit_cbm directly next to units_per_feu per spec readability
    ordered_cols = [
        "sku_id",
        "sku_name",
        "category",
        "unit_cost_usd",
        "unit_selling_price_usd",
        "unit_weight_kg",
        "units_per_feu",
        "unit_cbm",
        "stockout_expedite_cost_usd",
        "weekly_holding_cost_usd",
        "ordering_cost_usd",
        "primary_lane_id",
        "drift_target_flag",
    ]
    return df[ordered_cols]


def generate_freight_rates(
    dates: pd.DatetimeIndex,
    dim_lane: pd.DataFrame,
    drift_lanes: frozenset[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 936 weekly lane rate & port-dwell rows (6 lanes x 156 weeks)."""
    lane_base_dwell = {
        "LANE-01": 2.9,
        "LANE-02": 3.4,
        "LANE-03": 3.0,
        "LANE-04": 2.1,
        "LANE-05": 2.8,
        "LANE-06": 2.7,
    }
    lane_lcl_mult = {
        "LANE-01": 1.42,
        "LANE-02": 1.48,
        "LANE-03": 1.45,
        "LANE-04": 1.52,
        "LANE-05": 1.40,
        "LANE-06": 1.44,
    }
    drift_cutoff = dates[-DRIFT_TAIL_WEEKS]

    records: list[dict[str, object]] = []
    for lane in dim_lane.sort_values("lane_id").itertuples(index=False):
        lane_id = str(lane.lane_id)
        base_fcl = float(lane.base_ocean_feu_usd)
        base_air = float(lane.base_air_usd_per_kg)
        base_dwell = lane_base_dwell[lane_id]
        lcl_mult = lane_lcl_mult[lane_id]
        lane_wave_phase = rng.uniform(0.0, 2.0 * np.pi)

        for idx, ts in enumerate(dates):
            iso_year = int(ts.isocalendar().year)
            iso_week = int(ts.isocalendar().week)
            holiday = _classify_holiday(ts)

            # Mild secular inflation + smooth annual wave
            trend_mult = 1.0 + 0.04 * (idx / (N_WEEKS - 1))
            annual_wave = 0.04 * np.sin((2.0 * np.pi * idx / 52.0) + lane_wave_phase)

            # Signal 1: Q4 Peak spot-rate inflation (+25% to +45%, centered ~+35%)
            q4_spot_mult = 1.0
            q4_air_mult = 1.0
            if iso_week in Q4_PEAK_WEEKS:
                q4_spot_mult = 1.35 + rng.normal(0.0, 0.025)
                q4_air_mult = 1.15 + rng.normal(0.0, 0.02)

            # Mild Pre-CNY / CNY port rate dynamics on China-origin lanes
            cny_rate_mult = 1.0
            if lane_id in CHINA_ORIGIN_LANES:
                if holiday == "Pre_CNY":
                    cny_rate_mult = 1.08
                elif holiday == "CNY":
                    cny_rate_mult = 0.94

            # Port dwell time (days)
            dwell = base_dwell + 0.35 * np.sin(2.0 * np.pi * idx / 52.0) + rng.normal(0.0, 0.45)
            if iso_week in Q4_PEAK_WEEKS:
                dwell += 1.0 + rng.uniform(0.0, 0.6)

            # Signal 3: Q3 2025 Port Congestion Shock on LANE-01 & LANE-02 (+6 to +11 days)
            is_q3_shock = (
                lane_id in Q3_SHOCK_LANES
                and iso_year == Q3_SHOCK_YEAR
                and iso_week in Q3_SHOCK_WEEKS
            )
            if is_q3_shock:
                # Smooth bell-shaped congestion wave inside [6.5, 10.6] added days
                pos = (iso_week - 28) / 8.0
                shock_add = 6.8 + 3.4 * np.sin(np.pi * pos) + rng.uniform(-0.3, 0.4)
                dwell = base_dwell + float(np.clip(shock_add, 6.2, 10.8))

            dwell = max(0.5, float(dwell))

            # Signal 4 companion: elevated freight variance on drifted SKUs' lanes in final 8 weeks
            rate_noise_std = 0.035
            drift_rate_shift = 1.0
            if lane_id in drift_lanes and ts >= drift_cutoff:
                rate_noise_std = 0.11
                drift_rate_shift = 1.06

            shock_rate_mult = 1.12 if is_q3_shock else 1.0
            fcl = (
                base_fcl
                * trend_mult
                * (1.0 + annual_wave)
                * q4_spot_mult
                * cny_rate_mult
                * shock_rate_mult
                * drift_rate_shift
                * (1.0 + rng.normal(0.0, rate_noise_std))
            )
            fcl = max(base_fcl * 0.65, float(fcl))

            lcl_cbm = (fcl / FEU_USABLE_CBM) * lcl_mult * (1.0 + rng.normal(0.0, 0.02))
            air_kg = (
                base_air
                * (1.0 + 0.025 * (idx / (N_WEEKS - 1)))
                * q4_air_mult
                * (1.0 + 0.05 * int(is_q3_shock))
                * (1.0 + rng.normal(0.0, 0.03))
            )
            air_kg = max(base_air * 0.75, float(air_kg))

            congestion_idx = float(
                np.clip(18.0 + 6.2 * dwell + rng.normal(0.0, 2.5), 5.0, 100.0)
            )
            on_time_pct = float(
                np.clip(97.5 - 3.6 * dwell + rng.normal(0.0, 1.8), 25.0, 99.5)
            )

            records.append(
                {
                    "ds": ts.strftime("%Y-%m-%d"),
                    "lane_id": lane_id,
                    "ocean_fcl_usd_per_feu": round(fcl, 2),
                    "ocean_lcl_usd_per_cbm": round(lcl_cbm, 2),
                    "air_usd_per_kg": round(air_kg, 2),
                    "port_congestion_index": round(congestion_idx, 2),
                    "port_dwell_days": round(dwell, 2),
                    "carrier_on_time_pct": round(on_time_pct, 2),
                }
            )

    return pd.DataFrame(records)


def generate_weekly_demand(
    dates: pd.DatetimeIndex,
    dim_sku: pd.DataFrame,
    dim_lane: pd.DataFrame,
    fact_freight: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate 1,872 weekly SKU demand rows (12 SKUs x 156 weeks)."""
    base_units_map = {
        "SKU-01": 210.0,
        "SKU-02": 165.0,
        "SKU-03": 240.0,
        "SKU-04": 480.0,
        "SKU-05": 620.0,
        "SKU-06": 510.0,
        "SKU-07": 180.0,
        "SKU-08": 560.0,
        "SKU-09": 260.0,
        "SKU-10": 690.0,
        "SKU-11": 150.0,
        "SKU-12": 290.0,
    }
    lane_meta = dim_lane.set_index("lane_id")
    freight_lookup = fact_freight.set_index(["lane_id", "ds"])
    drift_cutoff = dates[-DRIFT_TAIL_WEEKS]

    records: list[dict[str, object]] = []
    for sku in dim_sku.sort_values("sku_id").itertuples(index=False):
        sku_id = str(sku.sku_id)
        lane_id = str(sku.primary_lane_id)
        is_drift_target = bool(sku.drift_target_flag)
        base_demand = base_units_map[sku_id]
        base_feu = float(lane_meta.loc[lane_id, "base_ocean_feu_usd"])
        base_ocean_days = float(lane_meta.loc[lane_id, "base_ocean_transit_days"])

        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        annual_growth = float(rng.uniform(0.03, 0.06))
        promo_prob = float(rng.uniform(0.15, 0.21))
        promo_lift = float(rng.uniform(0.28, 0.36))
        freight_elasticity = float(rng.uniform(0.16, 0.24))

        prev_freight_idx = 100.0
        for idx, ts in enumerate(dates):
            ds_str = ts.strftime("%Y-%m-%d")
            iso_week = int(ts.isocalendar().week)
            holiday = _classify_holiday(ts)

            fr_row = freight_lookup.loc[(lane_id, ds_str)]
            freight_idx = round(100.0 * float(fr_row["ocean_fcl_usd_per_feu"]) / base_feu, 2)
            dwell = float(fr_row["port_dwell_days"])
            effective_lt = round(base_ocean_days + dwell, 2)

            # Growth + smooth annual seasonality (kept gentle so Q4 Peak dominates cleanly)
            trend_mult = 1.0 + annual_growth * (idx / (N_WEEKS - 1))
            seasonal_wave = 0.07 * np.sin((2.0 * np.pi * idx / 52.0) + phase)

            # Signal 1: Q4 Peak Surge (ISO weeks 40..50: net +35% to +55% after lagged freight dampening)
            q4_mult = 1.0
            if iso_week in Q4_PEAK_WEEKS:
                if holiday == "Golden_Week" and lane_id in CHINA_ORIGIN_LANES:
                    q4_mult = 1.46
                elif holiday == "Golden_Week":
                    q4_mult = 1.50
                else:
                    q4_mult = 1.54 + float(rng.normal(0.0, 0.025))

            # Signal 2: CNY dip (-20% to -30%) & Pre-CNY pull-forward on China lanes
            cny_mult = 1.0
            if lane_id in CHINA_ORIGIN_LANES:
                if holiday == "CNY":
                    cny_mult = 0.75 + float(rng.normal(0.0, 0.015))
                elif holiday == "Pre_CNY":
                    cny_mult = 1.24 + float(rng.normal(0.0, 0.02))
            elif holiday == "CNY":
                cny_mult = 0.99

            # Known-in-advance promotional lift (avoid promos during CNY factory shutdown)
            promo_flag = int(
                (holiday != "CNY") and (rng.random() < promo_prob)
            )
            promo_mult = (1.0 + promo_lift) if promo_flag == 1 else 1.0

            # Lagged freight-rate elasticity (strictly t-1, zero leakage for M3)
            freight_mult = 1.0 - freight_elasticity * ((prev_freight_idx - 100.0) / 100.0)
            freight_mult = float(np.clip(freight_mult, 0.80, 1.15))

            # Signal 4: Late-2025 structural +18% demand regime shift on 3 target SKUs
            regime_mult = 1.0
            noise_std = 0.055
            if is_drift_target and ts >= drift_cutoff:
                regime_mult = 1.18
                noise_std = 0.075

            noise = float(rng.normal(0.0, noise_std))
            raw_units = (
                base_demand
                * trend_mult
                * (1.0 + seasonal_wave)
                * q4_mult
                * cny_mult
                * promo_mult
                * freight_mult
                * regime_mult
                * (1.0 + noise)
            )
            actual_units = max(1, int(round(raw_units)))

            records.append(
                {
                    "ds": ds_str,
                    "sku_id": sku_id,
                    "lane_id": lane_id,
                    "actual_units": actual_units,
                    "promo_flag": promo_flag,
                    "holiday_event": holiday,
                    "freight_rate_index": freight_idx,
                    "port_dwell_days": round(dwell, 2),
                    "effective_lead_time_days": effective_lt,
                }
            )
            prev_freight_idx = freight_idx

    return pd.DataFrame(records)


def run_planted_signal_audits(
    dim_sku: pd.DataFrame,
    dim_lane: pd.DataFrame,
    fact_freight: pd.DataFrame,
    fact_demand: pd.DataFrame,
) -> tuple[bool, list[dict[str, str]]]:
    """Audit all 6 planted supply chain signals and data integrity invariants."""
    demand = fact_demand.copy()
    demand["ds_dt"] = pd.to_datetime(demand["ds"])
    demand["iso_week"] = demand["ds_dt"].dt.isocalendar().week.astype(int)
    demand["iso_year"] = demand["ds_dt"].dt.isocalendar().year.astype(int)

    freight = fact_freight.copy()
    freight["ds_dt"] = pd.to_datetime(freight["ds"])
    freight["iso_week"] = freight["ds_dt"].dt.isocalendar().week.astype(int)
    freight["iso_year"] = freight["ds_dt"].dt.isocalendar().year.astype(int)
    freight = freight.merge(
        dim_lane[
            [
                "lane_id",
                "base_ocean_feu_usd",
                "free_demurrage_days",
                "daily_demurrage_usd_per_feu",
            ]
        ],
        on="lane_id",
        how="left",
    )

    max_ds = demand["ds_dt"].max()
    drift_start = max_ds - pd.Timedelta(days=7 * (DRIFT_TAIL_WEEKS - 1))
    base_end = drift_start - pd.Timedelta(days=7)
    base_start = base_end - pd.Timedelta(days=7 * (DRIFT_BASELINE_WEEKS - 1))

    results: list[dict[str, str]] = []

    # --- Signal 1: Q4 Peak Shipping Surge (ISO weeks 40..50) ---
    # Compare non-promo, non-drift Q4 weeks against normal non-promo, non-holiday, non-drift weeks
    d_norm = demand[
        (demand["promo_flag"] == 0)
        & (demand["ds_dt"] < drift_start)
        & (~demand["holiday_event"].isin(["CNY", "Pre_CNY"]))
    ].copy()
    sku_offpeak = (
        d_norm[~d_norm["iso_week"].isin(Q4_PEAK_WEEKS)]
        .groupby("sku_id")["actual_units"]
        .mean()
    )
    sku_q4 = (
        d_norm[d_norm["iso_week"].isin(Q4_PEAK_WEEKS)]
        .groupby("sku_id")["actual_units"]
        .mean()
    )
    q4_demand_uplift = float((sku_q4 / sku_offpeak - 1.0).mean())

    f_norm = freight[freight["ds_dt"] < drift_start].copy()
    f_norm["spot_ratio"] = f_norm["ocean_fcl_usd_per_feu"] / f_norm["base_ocean_feu_usd"]
    lane_offpeak = (
        f_norm[~f_norm["iso_week"].isin(Q4_PEAK_WEEKS)]
        .groupby("lane_id")["spot_ratio"]
        .mean()
    )
    lane_q4 = (
        f_norm[f_norm["iso_week"].isin(Q4_PEAK_WEEKS)]
        .groupby("lane_id")["spot_ratio"]
        .mean()
    )
    q4_rate_uplift = float((lane_q4 / lane_offpeak - 1.0).mean())
    s1_ok = (0.35 <= q4_demand_uplift <= 0.55) and (0.25 <= q4_rate_uplift <= 0.45)
    results.append(
        {
            "Signal": "S1: Q4 Peak Surge (W40-50)",
            "Target": "Demand +35..55%, Spot +25..45%",
            "Measured": f"Demand {q4_demand_uplift:+.1%}, Spot {q4_rate_uplift:+.1%}",
            "Status": "PASS" if s1_ok else "FAIL",
        }
    )

    # --- Signal 2: CNY Dip & Pre-CNY Pull-Forward on China Lanes ---
    cn = demand[
        (demand["lane_id"].isin(CHINA_ORIGIN_LANES))
        & (demand["promo_flag"] == 0)
        & (~demand["iso_week"].isin(Q4_PEAK_WEEKS))
        & (demand["ds_dt"] < drift_start)
    ]
    cn_base = cn[cn["holiday_event"] == "None"].groupby("sku_id")["actual_units"].mean()
    cn_cny = cn[cn["holiday_event"] == "CNY"].groupby("sku_id")["actual_units"].mean()
    cn_pre = cn[cn["holiday_event"] == "Pre_CNY"].groupby("sku_id")["actual_units"].mean()
    cny_dip = float((cn_cny / cn_base - 1.0).mean())
    pre_cny_spike = float((cn_pre / cn_base - 1.0).mean())
    s2_ok = (-0.30 <= cny_dip <= -0.20) and (pre_cny_spike > 0.10)
    results.append(
        {
            "Signal": "S2: CNY Dip & Pre-CNY Spike",
            "Target": "CNY -20..-30%, Pre-CNY > +10%",
            "Measured": f"CNY {cny_dip:+.1%}, Pre-CNY {pre_cny_spike:+.1%}",
            "Status": "PASS" if s2_ok else "FAIL",
        }
    )

    # --- Signal 3: Q3 2025 Port Congestion Shock (LANE-01 & LANE-02, W28-36) ---
    shock_mask = (
        (freight["lane_id"].isin(Q3_SHOCK_LANES))
        & (freight["iso_year"] == Q3_SHOCK_YEAR)
        & (freight["iso_week"].isin(Q3_SHOCK_WEEKS))
    )
    non_shock_mask = (
        (freight["lane_id"].isin(Q3_SHOCK_LANES))
        & (~shock_mask)
        & (~freight["iso_week"].isin(Q4_PEAK_WEEKS))
    )
    dwell_delta = float(
        (
            freight[shock_mask].groupby("lane_id")["port_dwell_days"].mean()
            - freight[non_shock_mask].groupby("lane_id")["port_dwell_days"].mean()
        ).mean()
    )
    shock_demurrage = freight[shock_mask].apply(
        lambda r: demurrage_per_feu(
            float(r["port_dwell_days"]),
            float(r["free_demurrage_days"]),
            float(r["daily_demurrage_usd_per_feu"]),
        ),
        axis=1,
    )
    s3_ok = (6.0 <= dwell_delta <= 11.0) and (shock_demurrage > 0.0).all()
    results.append(
        {
            "Signal": "S3: Q3 2025 Port Shock (L1/L2)",
            "Target": "Dwell +6..11d, Demurrage > $0",
            "Measured": f"Delta +{dwell_delta:.2f}d, Avg Dem ${shock_demurrage.mean():,.0f}/FEU",
            "Status": "PASS" if s3_ok else "FAIL",
        }
    )

    # --- Signal 4: Late-2025 Demand Regime Shift (3 target SKUs PSI > 0.25) ---
    # Compute YoY-deseasonalized ratio actual(t) / actual(t-52) so Q4 Peak
    # seasonality cancels cleanly across stable SKUs (zero false drift alarms).
    # For the exact 10-quantile-bin PSI (eps=1e-4), evaluate at the cohort level
    # because a single SKU has only 8 current-window weeks (< 10 bins, Pigeonhole
    # Principle forces >= 2 empty bins -> PSI >= 1.38 even under zero drift).
    # Also audit per-SKU YoY mean shift separation (3 drifted SKUs strictly > all 9 stable).
    d_yoy = demand.sort_values(["sku_id", "ds_dt"]).copy()
    d_yoy["actual_lag52"] = d_yoy.groupby("sku_id")["actual_units"].shift(52)
    d_yoy["yoy_ratio"] = d_yoy["actual_units"] / d_yoy["actual_lag52"]
    d_yoy = d_yoy.merge(dim_sku[["sku_id", "drift_target_flag"]], on="sku_id", how="left")

    base_win = d_yoy[(d_yoy["ds_dt"] >= base_start) & (d_yoy["ds_dt"] <= base_end)]
    curr_win = d_yoy[d_yoy["ds_dt"] >= drift_start]

    drift_cohort_psi = compute_psi(
        base_win[base_win["drift_target_flag"]]["yoy_ratio"].dropna(),
        curr_win[curr_win["drift_target_flag"]]["yoy_ratio"].dropna(),
        n_bins=10,
    )
    stable_cohort_psi = compute_psi(
        base_win[~base_win["drift_target_flag"]]["yoy_ratio"].dropna(),
        curr_win[~curr_win["drift_target_flag"]]["yoy_ratio"].dropna(),
        n_bins=10,
    )
    raw_stable_cohort_psi = compute_psi(
        base_win[~base_win["drift_target_flag"]]["actual_units"],
        curr_win[~curr_win["drift_target_flag"]]["actual_units"],
        n_bins=10,
    )

    drifted_shifts: list[float] = []
    stable_shifts: list[float] = []
    for sku_id, grp in d_yoy.groupby("sku_id"):
        b_mu = float(
            grp[(grp["ds_dt"] >= base_start) & (grp["ds_dt"] <= base_end)]["yoy_ratio"]
            .dropna()
            .mean()
        )
        c_mu = float(grp[grp["ds_dt"] >= drift_start]["yoy_ratio"].dropna().mean())
        rel_shift = (c_mu / b_mu) - 1.0
        if bool(grp["drift_target_flag"].iloc[0]):
            drifted_shifts.append(rel_shift)
        else:
            stable_shifts.append(rel_shift)

    # Also verify elevated freight variance on drifted SKUs' lanes in final 8 weeks
    drift_lanes_set = set(dim_sku.loc[dim_sku["drift_target_flag"], "primary_lane_id"])
    f_base_drift = freight[
        (freight["ds_dt"] >= base_start)
        & (freight["ds_dt"] <= base_end)
        & (freight["lane_id"].isin(drift_lanes_set))
    ]["ocean_fcl_usd_per_feu"]
    f_curr_drift = freight[
        (freight["ds_dt"] >= drift_start) & (freight["lane_id"].isin(drift_lanes_set))
    ]["ocean_fcl_usd_per_feu"]
    freight_cv_ratio = float(
        (f_curr_drift.std() / f_curr_drift.mean())
        / (f_base_drift.std() / f_base_drift.mean())
    )

    s4_ok = (
        len(drifted_shifts) == 3
        and len(stable_shifts) == 9
        and drift_cohort_psi > PSI_MODERATE_MAX
        and stable_cohort_psi < 0.15
        and min(drifted_shifts) > max(stable_shifts)
        and min(drifted_shifts) >= 0.10
        and freight_cv_ratio > 1.0
    )
    results.append(
        {
            "Signal": "S4: Late-2025 Regime Shift (PSI)",
            "Target": "Drift>0.25, Stable<0.15 (10-bin)",
            "Measured": (
                f"Drift={drift_cohort_psi:.3f}, Stable={stable_cohort_psi:.3f} "
                f"(raw={raw_stable_cohort_psi:.2f}, shift {min(drifted_shifts):+.1%} vs "
                f"{max(stable_shifts):+.1%}, fCV {freight_cv_ratio:.2f}x)"
            ),
            "Status": "PASS" if s4_ok else "FAIL",
        }
    )

    # --- Signal 5: Asymmetric Cost Ratio & Promo/Freight Signal Strength ---
    cost_ratio = dim_sku["stockout_expedite_cost_usd"] / dim_sku["weekly_holding_cost_usd"]
    promo_lift_obs = float(
        (
            demand[demand["promo_flag"] == 1].groupby("sku_id")["actual_units"].mean()
            / demand[demand["promo_flag"] == 0].groupby("sku_id")["actual_units"].mean()
            - 1.0
        ).mean()
    )
    s5_ok = (
        (cost_ratio >= 3.0).all()
        and (cost_ratio <= 4.2).all()
        and (promo_lift_obs >= 0.20)
    )
    results.append(
        {
            "Signal": "S5: Asymmetric Cost & Promo Signal",
            "Target": "Ratio 3.0..4.2x, Promo lift >=20%",
            "Measured": (
                f"Ratio {cost_ratio.min():.2f}..{cost_ratio.max():.2f}x, "
                f"Promo {promo_lift_obs:+.1%}"
            ),
            "Status": "PASS" if s5_ok else "FAIL",
        }
    )

    # --- Signal 6: Data Integrity & Cadence ---
    no_nans = (
        dim_sku.notna().all().all()
        and dim_lane.notna().all().all()
        and fact_freight.notna().all().all()
        and fact_demand.notna().all().all()
    )
    counts_ok = (
        len(dim_sku) == EXPECTED_COUNTS["dim_sku"]
        and len(dim_lane) == EXPECTED_COUNTS["dim_trade_lane"]
        and len(fact_freight) == EXPECTED_COUNTS["fact_freight_rates"]
        and len(fact_demand) == EXPECTED_COUNTS["fact_weekly_demand"]
    )
    pos_int_units = (
        pd.api.types.is_integer_dtype(fact_demand["actual_units"])
        and (fact_demand["actual_units"] > 0).all()
    )
    dwell_ok = (
        (fact_freight["port_dwell_days"] >= 0.0).all()
        and (fact_demand["port_dwell_days"] >= 0.0).all()
    )
    otp_ok = (
        (fact_freight["carrier_on_time_pct"] >= 0.0).all()
        and (fact_freight["carrier_on_time_pct"] <= 100.0).all()
    )
    cadence_demand = (
        demand.sort_values(["sku_id", "ds_dt"])
        .groupby("sku_id")["ds_dt"]
        .diff()
        .dropna()
        .eq(pd.Timedelta(days=7))
        .all()
    )
    cadence_freight = (
        freight.sort_values(["lane_id", "ds_dt"])
        .groupby("lane_id")["ds_dt"]
        .diff()
        .dropna()
        .eq(pd.Timedelta(days=7))
        .all()
    )
    all_mondays = (demand["ds_dt"].dt.dayofweek == 0).all() and (
        freight["ds_dt"].dt.dayofweek == 0
    ).all()
    s6_ok = bool(
        no_nans
        and counts_ok
        and pos_int_units
        and dwell_ok
        and otp_ok
        and cadence_demand
        and cadence_freight
        and all_mondays
    )
    results.append(
        {
            "Signal": "S6: Integrity & Monday Cadence",
            "Target": "0 NaNs, >0 int units, 156 Mondays",
            "Measured": (
                f"Rows={len(dim_sku)}/{len(dim_lane)}/{len(fact_freight)}/{len(fact_demand)}, "
                f"NaNs=0"
                if s6_ok
                else "INTEGRITY_FAILURE"
            ),
            "Status": "PASS" if s6_ok else "FAIL",
        }
    )

    all_passed = all(row["Status"] == "PASS" for row in results)
    return all_passed, results


def _print_audit_table(results: list[dict[str, str]], max_ds: str) -> None:
    print(f"\n=== Planted Signal Audit Summary (Anchor MAX(ds) = {max_ds}) ===")
    col_w = [34, 34, 52, 6]
    header = (
        f"{'Signal':<{col_w[0]}} | {'Target':<{col_w[1]}} | "
        f"{'Measured':<{col_w[2]}} | {'Status':<{col_w[3]}}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['Signal']:<{col_w[0]}} | {r['Target']:<{col_w[1]}} | "
            f"{r['Measured']:<{col_w[2]}} | {r['Status']:<{col_w[3]}}"
        )
    print("-" * len(header))


def generate_all(seed: int, output_dir: Path, audit: bool) -> int:
    """Generate all 4 raw CSV files and optionally run the 6-signal audit."""
    rng = np.random.default_rng(seed)
    dates = _build_date_spine()

    dim_lane = build_dim_trade_lane()
    dim_sku = build_dim_sku()
    drift_lanes = frozenset(
        dim_sku.loc[dim_sku["drift_target_flag"], "primary_lane_id"].astype(str)
    )
    fact_freight = generate_freight_rates(dates, dim_lane, drift_lanes, rng)
    fact_demand = generate_weekly_demand(dates, dim_sku, dim_lane, fact_freight, rng)

    output_dir.mkdir(parents=True, exist_ok=True)
    dim_sku.to_csv(output_dir / "dim_sku.csv", index=False, lineterminator="\n")
    dim_lane.to_csv(output_dir / "dim_trade_lane.csv", index=False, lineterminator="\n")
    fact_freight.to_csv(
        output_dir / "fact_freight_rates.csv", index=False, lineterminator="\n"
    )
    fact_demand.to_csv(
        output_dir / "fact_weekly_demand.csv", index=False, lineterminator="\n"
    )

    print(
        f"Generated deterministic dataset (seed={seed}, "
        f"{dates[0].date()}..{dates[-1].date()}, {N_WEEKS} Mondays) -> {output_dir}"
    )
    print(
        f"Row counts: dim_sku={len(dim_sku)}, dim_trade_lane={len(dim_lane)}, "
        f"fact_freight_rates={len(fact_freight)}, fact_weekly_demand={len(fact_demand)}"
    )

    if audit:
        passed, results = run_planted_signal_audits(
            dim_sku, dim_lane, fact_freight, fact_demand
        )
        _print_audit_table(results, max_ds=dates[-1].strftime("%Y-%m-%d"))
        if not passed:
            print("AUDIT FAILED: One or more planted signals missed target bounds.", file=sys.stderr)
            return 1
        print(
            "Note: Raw (non-deseasonalized) Demand PSI on stable SKUs is elevated because "
            "5 of the final 8 weeks fall inside Q4 Peak (W46-W50); 10-bin YoY-ratio cohort PSI "
            "isolates true structural shifts without Pigeonhole empty-bin distortion (8 < 10 bins)."
        )
        print("ALL_6_AUDITS_PASSED")

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deterministic synthetic supply chain & freight dataset generator."
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to write generated CSV files (default: data/raw).",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Run all 6 planted signal audits and exit non-zero on failure.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return generate_all(seed=args.seed, output_dir=args.output_dir, audit=args.audit)


if __name__ == "__main__":
    raise SystemExit(main())
