"""Stochastic Safety Stock, Reorder Point (ROP), EOQ & 12-week sawtooth simulator.

Provides both:
  - A fast (< 5 ms), zero-ML-dependency API imported by the Streamlit dashboard
    for live interactive slider simulations.
  - A CLI generating ``data/processed/inventory_policy_baseline.parquet`` across
    all 12 SKUs and 4 Cycle Service Levels (0.90, 0.95, 0.98, 0.99).

Usage:
    python -m src.inventory_simulator
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from src.metrics import (
    DAYS_PER_WEEK,
    eoq,
    reorder_point,
    stochastic_safety_stock,
)

RAW_DIR: Final[Path] = Path("data/raw")
PROCESSED_DIR: Final[Path] = Path("data/processed")

BASELINE_CSLS: Final[tuple[float, ...]] = (0.90, 0.95, 0.98, 0.99)
DEFAULT_CSL: Final[float] = 0.95
SIM_WEEKS: Final[int] = 12


def compute_sku_inventory_policy(
    avg_d_w: float,
    sigma_d_w: float,
    avg_lt_days: float,
    sigma_lt_days: float,
    service_level: float,
    unit_cost_usd: float,
    weekly_holding_cost_usd: float,
    ordering_cost_usd: float,
    stockout_expedite_cost_usd: float,
) -> dict[str, float | int]:
    """Compute stochastic inventory policy metrics using ``src.metrics`` exclusively."""
    ss_exact = stochastic_safety_stock(
        avg_d_w=avg_d_w,
        sigma_d_w=sigma_d_w,
        avg_lt_days=avg_lt_days,
        sigma_lt_days=sigma_lt_days,
        service_level=service_level,
    )
    rop_exact, rop_ceil = reorder_point(
        avg_d_w=avg_d_w,
        avg_lt_days=avg_lt_days,
        safety_stock=ss_exact,
    )
    eoq_exact = eoq(
        avg_d_w=avg_d_w,
        ordering_cost_usd=ordering_cost_usd,
        weekly_holding_cost_usd=weekly_holding_cost_usd,
    )
    eoq_ceil = int(math.ceil(eoq_exact))
    working_capital_usd = (ss_exact + (eoq_exact / 2.0)) * unit_cost_usd

    # Naive static benchmark: 14 days (2 weeks) of average cover
    naive_14d_cover_units = avg_d_w * 2.0
    naive_wc_usd = (naive_14d_cover_units + (eoq_exact / 2.0)) * unit_cost_usd
    expected_stockout_risk_pct = 1.0 - service_level
    expected_annual_expedite_usd = (
        avg_d_w * 52.0 * expected_stockout_risk_pct * stockout_expedite_cost_usd
    )

    return {
        "service_level": float(service_level),
        "avg_d_w": float(avg_d_w),
        "sigma_d_w": float(sigma_d_w),
        "avg_lt_days": float(avg_lt_days),
        "sigma_lt_days": float(sigma_lt_days),
        "safety_stock_units": float(ss_exact),
        "rop_units_exact": float(rop_exact),
        "rop_units_ceil": int(rop_ceil),
        "eoq_units": float(eoq_exact),
        "eoq_units_ceil": int(eoq_ceil),
        "working_capital_usd": float(working_capital_usd),
        "naive_14d_cover_units": float(naive_14d_cover_units),
        "working_capital_vs_naive_usd": float(working_capital_usd - naive_wc_usd),
        "expected_stockout_risk_pct": float(expected_stockout_risk_pct),
        "expected_annual_expedite_usd": float(expected_annual_expedite_usd),
        "annual_holding_cost_usd": float((ss_exact + (eoq_exact / 2.0)) * weekly_holding_cost_usd * 52.0),
    }


def simulate_sawtooth_12w(
    forecast_series: ArrayLike,
    initial_on_hand: float,
    rop_units: float,
    eoq_units: float,
    avg_lt_days: float,
    sigma_lt_days: float,
    demand_multiplier: float = 1.0,
    lt_shock_days: float = 0.0,
    safety_stock_units: float = 0.0,
    start_dates: ArrayLike | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate a 12-week inventory trajectory using daily sub-stepping (84 days).

    Uses continuous-review ``(s, Q)`` logic on Inventory Position
    (``on_hand + in_transit <= rop_units``) with deterministic integer-day
    arrival scheduling so fractional lead times and ``+7d / +14d`` port shocks
    accurately shift replenishment receipts.
    """
    fc = np.asarray(forecast_series, dtype=np.float64).ravel()
    if fc.size < SIM_WEEKS:
        raise ValueError(f"forecast_series must have >= {SIM_WEEKS} weekly values, got {fc.size}.")
    fc = np.maximum(0.0, fc[:SIM_WEEKS] * float(demand_multiplier))

    if start_dates is None:
        dates = [f"Week {i + 1}" for i in range(SIM_WEEKS)]
    else:
        dates = [str(d)[:10] for d in list(start_dates)[:SIM_WEEKS]]

    rng = np.random.default_rng(seed)
    n_days = SIM_WEEKS * int(DAYS_PER_WEEK)
    on_hand = max(0.0, float(initial_on_hand))
    order_qty_fixed = max(1.0, float(math.ceil(eoq_units)))

    # Pending receipts keyed by arrival day index (0..n_days-1)
    receipts: dict[int, float] = {}
    weekly_rows: list[dict[str, object]] = []

    for wk in range(SIM_WEEKS):
        daily_demand = fc[wk] / DAYS_PER_WEEK
        wk_demand = 0.0
        wk_stockout = 0.0
        wk_order_flag = 0
        wk_order_qty = 0.0

        for d_in_wk in range(int(DAYS_PER_WEEK)):
            day_idx = wk * int(DAYS_PER_WEEK) + d_in_wk

            # 1. Receive any replenishment arriving today
            if day_idx in receipts:
                on_hand += receipts.pop(day_idx)

            # 2. Consume daily demand
            wk_demand += daily_demand
            if on_hand >= daily_demand:
                on_hand -= daily_demand
            else:
                wk_stockout += daily_demand - on_hand
                on_hand = 0.0

            # 3. Continuous-review (s, Q) trigger on inventory position
            in_transit = float(sum(receipts.values()))
            inv_pos = on_hand + in_transit
            if inv_pos <= rop_units:
                # Sample deterministic lead time + shock (minimum 1 day)
                jitter = float(rng.normal(0.0, max(0.0, sigma_lt_days) * 0.25))
                eff_lt_days = max(1, int(round(avg_lt_days + lt_shock_days + jitter)))
                arrival_day = day_idx + eff_lt_days
                receipts[arrival_day] = receipts.get(arrival_day, 0.0) + order_qty_fixed
                wk_order_flag = 1
                wk_order_qty += order_qty_fixed

        in_transit_end = float(sum(receipts.values()))
        weekly_rows.append(
            {
                "week_num": wk + 1,
                "ds": dates[wk],
                "demand_units": round(wk_demand, 2),
                "ending_on_hand": round(on_hand, 2),
                "in_transit_units": round(in_transit_end, 2),
                "order_placed_flag": int(wk_order_flag),
                "order_qty": round(wk_order_qty, 2),
                "stockout_units": round(wk_stockout, 2),
                "rop_units": round(float(rop_units), 2),
                "safety_stock_units": round(float(safety_stock_units), 2),
            }
        )

    return pd.DataFrame(weekly_rows)


def build_baseline_policies() -> pd.DataFrame:
    """Compute baseline inventory policies for all 12 SKUs x 4 target CSLs."""
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv").sort_values("sku_id")
    demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")
    demand["ds_dt"] = pd.to_datetime(demand["ds"])
    max_ds = demand["ds_dt"].max()
    # Anchor empirical stats to trailing 52 weeks ending at MAX(ds)
    recent = demand[demand["ds_dt"] > max_ds - pd.Timedelta(weeks=52)].copy()

    rows: list[dict[str, object]] = []
    for sku in dim_sku.itertuples(index=False):
        sku_id = str(sku.sku_id)
        sub = recent[recent["sku_id"] == sku_id]
        avg_d_w = float(sub["actual_units"].mean())
        sigma_d_w = float(sub["actual_units"].std(ddof=1))
        avg_lt_days = float(sub["effective_lead_time_days"].mean())
        sigma_lt_days = float(sub["effective_lead_time_days"].std(ddof=1))

        for csl in BASELINE_CSLS:
            pol = compute_sku_inventory_policy(
                avg_d_w=avg_d_w,
                sigma_d_w=sigma_d_w,
                avg_lt_days=avg_lt_days,
                sigma_lt_days=sigma_lt_days,
                service_level=csl,
                unit_cost_usd=float(sku.unit_cost_usd),
                weekly_holding_cost_usd=float(sku.weekly_holding_cost_usd),
                ordering_cost_usd=float(sku.ordering_cost_usd),
                stockout_expedite_cost_usd=float(sku.stockout_expedite_cost_usd),
            )
            rows.append(
                {
                    "sku_id": sku_id,
                    "sku_name": str(sku.sku_name),
                    "category": str(sku.category),
                    "lane_id": str(sku.primary_lane_id),
                    "as_of_date": max_ds.strftime("%Y-%m-%d"),
                    "is_default_csl": bool(abs(csl - DEFAULT_CSL) < 1e-9),
                    **{
                        k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in pol.items()
                    },
                }
            )

    return pd.DataFrame(rows)


def main() -> int:
    df = build_baseline_policies()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "inventory_policy_baseline.parquet"
    df.to_parquet(out_path, index=False)

    print(f"Wrote {out_path} ({len(df)} rows: 12 SKUs x {len(BASELINE_CSLS)} CSLs)")
    d95 = df[df["is_default_csl"]][
        [
            "sku_id",
            "lane_id",
            "avg_d_w",
            "avg_lt_days",
            "sigma_lt_days",
            "safety_stock_units",
            "rop_units_ceil",
            "eoq_units_ceil",
            "working_capital_usd",
            "working_capital_vs_naive_usd",
        ]
    ]
    print("\n=== Baseline Inventory Policy @ 95% CSL (Trailing 52 Weeks) ===")
    print(d95.to_string(index=False))
    print(
        f"\nPortfolio Working Capital @ 95% CSL: ${d95['working_capital_usd'].sum():,.0f} "
        f"(vs. 14d Naive delta: ${d95['working_capital_vs_naive_usd'].sum():+,.0f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
