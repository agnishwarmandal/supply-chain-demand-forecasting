"""6-lane EXIM freight trade-lane arbitrage & demurrage exposure engine.

Compares Ocean FCL, Ocean LCL, and Air Freight (``AIR_BRIDGE``) on both pure
Total Landed Cost (TLC) and Stockout-Risk-Adjusted Effective Cost per unit
using formulas imported exclusively from ``src.metrics``.

Outputs:
  - ``data/processed/freight_arbitrage.parquet`` (weekly SKU x lane detail)
  - ``data/processed/freight_lane_summary.parquet`` (6-lane executive rollup)
  - ``docs/assets/freight_arbitrage.png`` (300-DPI dual-panel executive chart)

Usage:
    python -m src.freight_arbitrage
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import demurrage_per_feu, total_landed_cost_per_unit

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RAW_DIR: Final[Path] = Path("data/raw")
PROCESSED_DIR: Final[Path] = Path("data/processed")
ASSETS_DIR: Final[Path] = Path("docs/assets")

LCL_CONSOLIDATION_DAYS: Final[float] = 2.0
BASE_OCEAN_STOCKOUT_PROB: Final[float] = 0.02
EXCESS_DWELL_PROB_SLOPE: Final[float] = 0.09
MAX_OCEAN_STOCKOUT_PROB: Final[float] = 0.65
AIR_RESIDUAL_STOCKOUT_PROB: Final[float] = 0.01


def _build_arbitrage_detail() -> pd.DataFrame:
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv")
    dim_lane = pd.read_csv(RAW_DIR / "dim_trade_lane.csv")
    freight = pd.read_csv(RAW_DIR / "fact_freight_rates.csv")
    demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")

    merged = (
        demand[["ds", "sku_id", "lane_id", "actual_units", "holiday_event"]]
        .merge(dim_sku, on="sku_id", how="left")
        .merge(dim_lane, on="lane_id", how="left")
        .merge(
            freight[
                [
                    "ds",
                    "lane_id",
                    "ocean_fcl_usd_per_feu",
                    "ocean_lcl_usd_per_cbm",
                    "air_usd_per_kg",
                    "port_congestion_index",
                    "port_dwell_days",
                    "carrier_on_time_pct",
                ]
            ],
            on=["ds", "lane_id"],
            how="left",
        )
    )
    merged["holiday_event"] = merged["holiday_event"].fillna("None").astype(str)
    merged["ds_dt"] = pd.to_datetime(merged["ds"])
    merged["iso_year"] = merged["ds_dt"].dt.isocalendar().year.astype(int)
    merged["iso_week"] = merged["ds_dt"].dt.isocalendar().week.astype(int)

    rows: list[dict[str, object]] = []
    for r in merged.itertuples(index=False):
        unit_cost = float(r.unit_cost_usd)
        units_per_feu = float(r.units_per_feu)
        unit_cbm = float(r.unit_cbm)
        unit_weight_kg = float(r.unit_weight_kg)
        duty_pct = float(r.customs_duty_pct)
        weekly_hold = float(r.weekly_holding_cost_usd)
        expedite_cost = float(r.stockout_expedite_cost_usd)

        base_ocean_days = float(r.base_ocean_transit_days)
        base_air_days = float(r.base_air_transit_days)
        dwell = float(r.port_dwell_days)
        free_days = float(r.free_demurrage_days)
        daily_dem = float(r.daily_demurrage_usd_per_feu)

        dem_feu = demurrage_per_feu(dwell, free_days, daily_dem)
        dem_per_unit = dem_feu / units_per_feu

        fcl_freight_unit = float(r.ocean_fcl_usd_per_feu) / units_per_feu
        lcl_freight_unit = float(r.ocean_lcl_usd_per_cbm) * unit_cbm
        air_freight_unit = float(r.air_usd_per_kg) * unit_weight_kg

        lt_fcl_days = base_ocean_days + dwell
        lt_lcl_days = base_ocean_days + dwell + LCL_CONSOLIDATION_DAYS
        lt_air_days = base_air_days

        tlc_fcl = total_landed_cost_per_unit(
            unit_cost=unit_cost,
            freight_per_unit=fcl_freight_unit,
            customs_duty_pct=duty_pct,
            demurrage_per_unit=dem_per_unit,
            effective_lead_time_days=lt_fcl_days,
            weekly_holding_cost_usd=weekly_hold,
        )
        tlc_lcl = total_landed_cost_per_unit(
            unit_cost=unit_cost,
            freight_per_unit=lcl_freight_unit,
            customs_duty_pct=duty_pct,
            demurrage_per_unit=dem_per_unit,
            effective_lead_time_days=lt_lcl_days,
            weekly_holding_cost_usd=weekly_hold,
        )
        tlc_air = total_landed_cost_per_unit(
            unit_cost=unit_cost,
            freight_per_unit=air_freight_unit,
            customs_duty_pct=duty_pct,
            demurrage_per_unit=0.0,
            effective_lead_time_days=lt_air_days,
            weekly_holding_cost_usd=weekly_hold,
        )

        # Stockout-risk-adjusted effective cost per unit
        excess_dwell = max(0.0, dwell - free_days)
        stockout_prob = float(
            np.clip(
                BASE_OCEAN_STOCKOUT_PROB + EXCESS_DWELL_PROB_SLOPE * excess_dwell,
                0.0,
                MAX_OCEAN_STOCKOUT_PROB,
            )
        )
        stockout_exposure_unit = stockout_prob * expedite_cost
        eff_fcl = tlc_fcl + stockout_exposure_unit
        eff_lcl = tlc_lcl + stockout_exposure_unit
        eff_air = tlc_air + (AIR_RESIDUAL_STOCKOUT_PROB * expedite_cost)

        mode_costs = {
            "OCEAN_FCL": eff_fcl,
            "OCEAN_LCL": eff_lcl,
            "AIR_BRIDGE": eff_air,
        }
        rec_mode = min(mode_costs, key=lambda k: mode_costs[k])
        min_eff = mode_costs[rec_mode]
        savings_unit = max(0.0, eff_fcl - min_eff)

        rows.append(
            {
                "ds": str(r.ds),
                "iso_year": int(r.iso_year),
                "iso_week": int(r.iso_week),
                "sku_id": str(r.sku_id),
                "sku_name": str(r.sku_name),
                "category": str(r.category),
                "lane_id": str(r.lane_id),
                "region_pair": str(r.region_pair),
                "actual_units": int(r.actual_units),
                "port_dwell_days": round(dwell, 2),
                "free_demurrage_days": round(free_days, 2),
                "excess_dwell_days": round(excess_dwell, 2),
                "demurrage_usd_per_feu": round(dem_feu, 2),
                "carrier_on_time_pct": round(float(r.carrier_on_time_pct), 2),
                "tlc_ocean_fcl": round(tlc_fcl, 4),
                "tlc_ocean_lcl": round(tlc_lcl, 4),
                "tlc_air": round(tlc_air, 4),
                "air_premium_vs_fcl": round(tlc_air - tlc_fcl, 4),
                "stockout_prob": round(stockout_prob, 4),
                "stockout_exposure_per_unit": round(stockout_exposure_unit, 4),
                "eff_cost_ocean_fcl": round(eff_fcl, 4),
                "eff_cost_ocean_lcl": round(eff_lcl, 4),
                "eff_cost_air": round(eff_air, 4),
                "recommended_mode": rec_mode,
                "arbitrage_savings_usd_per_unit": round(savings_unit, 4),
                "arbitrage_window_flag": bool(rec_mode == "AIR_BRIDGE"),
            }
        )

    return pd.DataFrame(rows)


def _build_lane_summary(detail: pd.DataFrame) -> pd.DataFrame:
    """Create 6-lane executive rollup anchored to MAX(ds)."""
    dim_lane = pd.read_csv(RAW_DIR / "dim_trade_lane.csv").sort_values("lane_id")
    max_ds = detail["ds"].max()
    q3_2025 = detail[(detail["iso_year"] == 2025) & (detail["iso_week"].between(28, 36))]
    latest = detail[detail["ds"] == max_ds]

    summary_rows: list[dict[str, object]] = []
    for lane in dim_lane.itertuples(index=False):
        lane_id = str(lane.lane_id)
        g_all = detail[detail["lane_id"] == lane_id]
        g_q3 = q3_2025[q3_2025["lane_id"] == lane_id]
        g_lat = latest[latest["lane_id"] == lane_id]

        air_count = int((g_all["recommended_mode"] == "AIR_BRIDGE").sum())
        q3_air_count = int((g_q3["recommended_mode"] == "AIR_BRIDGE").sum())
        peak_dwell_q3 = float(g_q3["port_dwell_days"].max()) if not g_q3.empty else 0.0
        avg_dem_q3 = float(g_q3["demurrage_usd_per_feu"].mean()) if not g_q3.empty else 0.0
        max_dem_feu = float(g_all["demurrage_usd_per_feu"].max())
        avg_fcl_tlc = float(g_all["tlc_ocean_fcl"].mean())
        avg_lcl_tlc = float(g_all["tlc_ocean_lcl"].mean())
        avg_air_tlc = float(g_all["tlc_air"].mean())
        latest_dwell = float(g_lat["port_dwell_days"].mean()) if not g_lat.empty else 0.0
        latest_dem = float(g_lat["demurrage_usd_per_feu"].mean()) if not g_lat.empty else 0.0
        potential_sav_usd = float(
            (g_all["arbitrage_savings_usd_per_unit"] * g_all["actual_units"]).sum()
        )

        if q3_air_count > 0 and avg_dem_q3 > 500.0:
            action = "Air-Bridge High-Margin SKUs During Congestion"
        elif air_count > 0:
            action = "Selective Air-Bridge on High-Value SKUs"
        elif latest_dem > 0.0:
            action = "Negotiate Extended Free Time; Keep Ocean FCL"
        else:
            action = "Maintain Ocean FCL Baseline"

        summary_rows.append(
            {
                "lane_id": lane_id,
                "origin_port": str(lane.origin_port),
                "destination_port": str(lane.destination_port),
                "region_pair": str(lane.region_pair),
                "as_of_date": str(max_ds),
                "latest_dwell_days": round(latest_dwell, 2),
                "latest_demurrage_usd_per_feu": round(latest_dem, 2),
                "q3_2025_peak_dwell_days": round(peak_dwell_q3, 2),
                "q3_2025_avg_demurrage_usd_per_feu": round(avg_dem_q3, 2),
                "max_demurrage_usd_per_feu": round(max_dem_feu, 2),
                "avg_tlc_ocean_fcl": round(avg_fcl_tlc, 2),
                "avg_tlc_ocean_lcl": round(avg_lcl_tlc, 2),
                "avg_tlc_air": round(avg_air_tlc, 2),
                "air_bridge_windows_total": air_count,
                "air_bridge_windows_q3_2025": q3_air_count,
                "est_arbitrage_savings_usd": round(potential_sav_usd, 2),
                "top_recommended_action": action,
            }
        )

    return pd.DataFrame(summary_rows)


def _plot_freight_arbitrage(lane_summary: pd.DataFrame, out_path: Path) -> None:
    """Create a 300-DPI dual-panel executive chart of TLC & Q3 2025 demurrage."""
    df = lane_summary.sort_values("lane_id").reset_index(drop=True)
    x = np.arange(len(df))
    labels = [
        f"{r.lane_id}\n{r.origin_port.split('(')[1].rstrip(')')}→\n{r.destination_port.split('(')[1].rstrip(')')}"
        for r in df.itertuples(index=False)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Average Total Landed Cost / Unit by Mode
    w = 0.25
    b1 = ax1.bar(x - w, df["avg_tlc_ocean_fcl"], width=w, color="#0F4C81", label="Ocean FCL", zorder=3)
    b2 = ax1.bar(x, df["avg_tlc_ocean_lcl"], width=w, color="#64748B", label="Ocean LCL (+2d)", zorder=3)
    b3 = ax1.bar(x + w, df["avg_tlc_air"], width=w, color="#0D9488", label="Air Freight", zorder=3)

    ax1.set_title(
        "Avg Total Landed Cost / Unit by Mode ($)\nIncludes Freight, Duty, Demurrage & Pipeline Holding",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Avg Landed Cost ($ / Unit)", fontsize=9.2, color="#334155")
    y1_max = float(df[["avg_tlc_ocean_fcl", "avg_tlc_ocean_lcl", "avg_tlc_air"]].to_numpy().max())
    ax1.set_ylim(0, y1_max * 1.24)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0)

    # Compact value labels above Air vs FCL for readability
    for rect in b1:
        val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2.0, val + y1_max * 0.015, f"${val:.0f}", ha="center", va="bottom", fontsize=6.5, color="#0F4C81", fontweight="bold")
    for rect in b3:
        val = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2.0, val + y1_max * 0.015, f"${val:.0f}", ha="center", va="bottom", fontsize=6.5, color="#0F766E", fontweight="bold")

    # Panel 2: Q3 2025 Congestion Shock — Avg Demurrage / FEU & Air-Bridge Count
    dem_vals = df["q3_2025_avg_demurrage_usd_per_feu"].to_numpy(dtype=np.float64)
    bar_colors = ["#DC2626" if v > 500.0 else "#94A3B8" for v in dem_vals]
    bars_d = ax2.bar(x, dem_vals, width=0.56, color=bar_colors, zorder=3)
    ax2.set_title(
        "Q3 2025 Port Congestion — Avg Demurrage / FEU\nRed = Congestion Hotspot (W28–W36 Shock)",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        pad=12,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Avg Demurrage ($ / FEU)", fontsize=9.2, color="#334155")
    y2_max = max(float(dem_vals.max()), 100.0)
    ax2.set_ylim(0, y2_max * 1.28)
    for bar, row, val in zip(bars_d, df.itertuples(index=False), dem_vals):
        q3_air = int(row.air_bridge_windows_q3_2025)
        lbl = f"${val:,.0f}\n({row.q3_2025_peak_dwell_days:.1f}d pk"
        if q3_air > 0:
            lbl += f" | {q3_air} Air)"
        else:
            lbl += ")"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + y2_max * 0.025,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if val > 500.0 else "normal",
            color="#991B1B" if val > 500.0 else "#334155",
        )

    for ax in (ax1, ax2):
        ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="y", colors="#475569", labelsize=8.4)

    total_air_windows = int(df["air_bridge_windows_total"].sum())
    total_savings = float(df["est_arbitrage_savings_usd"].sum())
    fig.suptitle(
        "6-Lane EXIM Freight Arbitrage & Q3 2025 Demurrage Exposure",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        (
            f"156 Weeks (2023-01-09 to 2025-12-29) | "
            f"Total AIR_BRIDGE SKU-Week Windows: {total_air_windows:,} | "
            f"Est. Historical Mode-Shift Savings: ${total_savings:,.0f}"
        ),
        ha="center",
        fontsize=8.6,
        color="#475569",
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.055, 1.0, 0.92])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    detail = _build_arbitrage_detail()
    summary = _build_lane_summary(detail)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    detail_path = PROCESSED_DIR / "freight_arbitrage.parquet"
    summary_path = PROCESSED_DIR / "freight_lane_summary.parquet"
    detail.to_parquet(detail_path, index=False)
    summary.to_parquet(summary_path, index=False)

    chart_path = ASSETS_DIR / "freight_arbitrage.png"
    _plot_freight_arbitrage(summary, chart_path)

    q3_air = int(
        detail[
            (detail["iso_year"] == 2025)
            & (detail["iso_week"].between(28, 36))
            & (detail["recommended_mode"] == "AIR_BRIDGE")
        ].shape[0]
    )
    print(f"Wrote {detail_path} ({len(detail):,} rows)")
    print(f"Wrote {summary_path} ({len(summary)} rows)")
    print(f"Chart saved: {chart_path} ({chart_path.stat().st_size:,} bytes)")
    print("\n=== 6-Lane Freight Arbitrage Summary ===")
    print(
        summary[
            [
                "lane_id",
                "q3_2025_peak_dwell_days",
                "q3_2025_avg_demurrage_usd_per_feu",
                "avg_tlc_ocean_fcl",
                "avg_tlc_ocean_lcl",
                "avg_tlc_air",
                "air_bridge_windows_total",
                "air_bridge_windows_q3_2025",
                "est_arbitrage_savings_usd",
            ]
        ].to_string(index=False)
    )
    print(
        f"\nMode distribution across {len(detail):,} SKU-weeks: "
        f"{detail['recommended_mode'].value_counts().to_dict()}"
    )
    print(f"Q3 2025 AIR_BRIDGE windows (W28-W36): {q3_air}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
