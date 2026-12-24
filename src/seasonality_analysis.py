"""STL seasonality decomposition & robust MAD residual shock detector.

Decomposes all 12 individual SKUs plus the portfolio aggregate series
(``sku_id="ALL"``) using ``statsmodels.tsa.seasonal.STL(period=52, robust=True)``,
flags anomalies using a scaled MAD modified Z-score (``|z| > 2.5``), writes
``data/processed/stl_decomposition.parquet``, and exports a 300-DPI 4-panel
chart at ``docs/assets/stl_decomposition.png``.

Usage:
    python -m src.seasonality_analysis
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RAW_DIR: Final[Path] = Path("data/raw")
PROCESSED_DIR: Final[Path] = Path("data/processed")
ASSETS_DIR: Final[Path] = Path("docs/assets")

STL_PERIOD: Final[int] = 52
MAD_SCALE: Final[float] = 1.4826  # Consistent estimator of sigma under normality
SHOCK_Z_THRESHOLD: Final[float] = 2.5

OUTPUT_COLS: Final[list[str]] = [
    "ds",
    "sku_id",
    "category",
    "lane_id",
    "observed",
    "trend",
    "seasonal",
    "residual",
    "mad",
    "modified_z",
    "is_shock",
    "shock_direction",
    "holiday_event",
    "seasonal_strength",
    "trend_strength",
]


def _compute_robust_sigma(residual: np.ndarray) -> tuple[float, float, float]:
    """Return ``(median_r, mad, robust_sigma)`` safely guarded against 3-cycle collapse.

    On series with exactly 3 seasonal cycles (``N = 156, period = 52``),
    ``STL(..., robust=True)`` assigns near-unit weights to the middle observation
    of each seasonal triplet, collapsing ``MAD`` toward 0. Whenever scaled MAD
    collapses below 15% of the sample std, fall back to sample ``std(ddof=1)``.
    """
    median_r = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median_r)))
    robust_sigma = MAD_SCALE * mad
    sample_sigma = float(np.std(residual, ddof=1))
    if sample_sigma > 1e-12 and robust_sigma < 0.15 * sample_sigma:
        robust_sigma = sample_sigma
    elif robust_sigma <= 1e-12:
        robust_sigma = 1.0
    return median_r, mad, robust_sigma


def _component_strength(component: np.ndarray, residual: np.ndarray) -> float:
    """Wang-Smith-Hyndman strength metric clipped to [0, 1]."""
    denom = float(np.var(component + residual, ddof=1))
    if denom <= 0.0:
        return 0.0
    var_r = float(np.var(residual, ddof=1))
    return float(np.clip(1.0 - (var_r / denom), 0.0, 1.0))


def _decompose_single_series(
    df_series: pd.DataFrame,
    sku_id: str,
    category: str,
    lane_id: str,
) -> pd.DataFrame:
    """Run robust STL(period=52) and MAD shock detection on one weekly series."""
    work = df_series.copy()
    work["ds_dt"] = pd.to_datetime(work["ds"])
    work = work.sort_values("ds_dt").reset_index(drop=True)

    if len(work) < 2 * STL_PERIOD:
        raise ValueError(
            f"Series {sku_id} has {len(work)} rows; need >= {2 * STL_PERIOD} for STL period={STL_PERIOD}."
        )
    diffs = work["ds_dt"].diff().dropna()
    if not (diffs == pd.Timedelta(days=7)).all():
        raise ValueError(f"Series {sku_id} does not have strict 7-day Monday cadence.")

    indexed = pd.Series(
        work["actual_units"].to_numpy(dtype=np.float64),
        index=pd.DatetimeIndex(work["ds_dt"], freq="W-MON"),
    )
    res = STL(indexed, period=STL_PERIOD, robust=True).fit()

    observed = indexed.to_numpy(dtype=np.float64)
    trend = np.asarray(res.trend, dtype=np.float64)
    seasonal = np.asarray(res.seasonal, dtype=np.float64)
    residual = np.asarray(res.resid, dtype=np.float64)

    median_r, mad, robust_sigma = _compute_robust_sigma(residual)

    modified_z = (residual - median_r) / robust_sigma
    is_shock = np.abs(modified_z) > SHOCK_Z_THRESHOLD
    shock_direction = np.where(
        modified_z > SHOCK_Z_THRESHOLD,
        "SPIKE",
        np.where(modified_z < -SHOCK_Z_THRESHOLD, "DIP", "NORMAL"),
    )

    s_strength = _component_strength(seasonal, residual)
    t_strength = _component_strength(trend, residual)

    return pd.DataFrame(
        {
            "ds": work["ds_dt"].dt.strftime("%Y-%m-%d"),
            "sku_id": sku_id,
            "category": category,
            "lane_id": lane_id,
            "observed": observed,
            "trend": trend,
            "seasonal": seasonal,
            "residual": residual,
            "mad": mad,
            "modified_z": modified_z,
            "is_shock": is_shock.astype(bool),
            "shock_direction": shock_direction,
            "holiday_event": work["holiday_event"].astype(str),
            "seasonal_strength": round(s_strength, 6),
            "trend_strength": round(t_strength, 6),
        }
    )[OUTPUT_COLS]


def _plot_portfolio_stl(portfolio_df: pd.DataFrame, out_path: Path) -> None:
    """Create a 300-DPI 4-panel executive STL decomposition chart for ALL SKUs."""
    df = portfolio_df.copy()
    df["ds_dt"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds_dt").reset_index(drop=True)
    dates = df["ds_dt"]

    median_r, _, robust_sigma = _compute_robust_sigma(df["residual"].to_numpy(dtype=np.float64))
    upper_band = median_r + SHOCK_Z_THRESHOLD * robust_sigma
    lower_band = median_r - SHOCK_Z_THRESHOLD * robust_sigma

    s_str = float(df["seasonal_strength"].iloc[0])
    t_str = float(df["trend_strength"].iloc[0])
    n_shocks = int(df["is_shock"].sum())

    fig, axes = plt.subplots(4, 1, figsize=(12.2, 8.8), sharex=True, dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    # Helper: soft Q4 Peak shading on Panel 1 & Panel 3
    q4_spans = [
        (pd.Timestamp("2023-10-02"), pd.Timestamp("2023-12-11")),
        (pd.Timestamp("2024-09-30"), pd.Timestamp("2024-12-09")),
        (pd.Timestamp("2025-09-29"), pd.Timestamp("2025-12-08")),
    ]

    # Panel 1: Observed
    ax = axes[0]
    for i, (start, end) in enumerate(q4_spans):
        ax.axvspan(
            start,
            end,
            color="#FEF3C7",
            alpha=0.55,
            zorder=0,
            label="Q4 Peak (W40–W50)" if i == 0 else None,
        )
    ax.plot(dates, df["observed"], color="#0F4C81", linewidth=1.8, zorder=3, label="Observed Units")
    ax.set_ylabel("Observed\n(Units/wk)", fontsize=9.2, fontweight="bold", color="#1E293B")
    ax.set_ylim(float(df["observed"].min()) * 0.88, float(df["observed"].max()) * 1.12)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0, ncol=2)

    # Panel 2: Trend
    ax = axes[1]
    ax.plot(dates, df["trend"], color="#0D9488", linewidth=2.1, zorder=3)
    ax.set_ylabel("Trend\n(Units/wk)", fontsize=9.2, fontweight="bold", color="#1E293B")
    t_pad = (float(df["trend"].max()) - float(df["trend"].min())) * 0.25
    ax.set_ylim(float(df["trend"].min()) - t_pad, float(df["trend"].max()) + t_pad)
    ax.text(
        0.01,
        0.80,
        f"Trend Strength: {t_str:.2f}",
        transform=ax.transAxes,
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color="#0D9488",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", linewidth=0.8),
    )

    # Panel 3: Seasonal with Q4 Peak & CNY Dip callouts
    ax = axes[2]
    ax.axhline(0.0, color="#94A3B8", linewidth=0.9, linestyle="-", zorder=1)
    ax.plot(dates, df["seasonal"], color="#D97706", linewidth=1.8, zorder=3)
    ax.set_ylabel("Seasonal\n(Units/wk)", fontsize=9.2, fontweight="bold", color="#1E293B")
    s_min, s_max = float(df["seasonal"].min()), float(df["seasonal"].max())
    s_span = max(s_max - s_min, 1.0)
    ax.set_ylim(s_min - 0.30 * s_span, s_max + 0.36 * s_span)
    ax.text(
        0.01,
        0.80,
        f"Seasonal Strength: {s_str:.2f}",
        transform=ax.transAxes,
        ha="left",
        fontsize=8.2,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#FDE68A", linewidth=0.8),
    )

    # Annotate 2024 Q4 Peak & 2024 CNY Dip cleanly in mid-canvas
    s_2024_q4 = df[(df["ds_dt"] >= "2024-10-01") & (df["ds_dt"] <= "2024-12-15")]
    peak_idx = s_2024_q4["seasonal"].idxmax()
    ax.annotate(
        "Q4 Peak Surge",
        xy=(df.loc[peak_idx, "ds_dt"], df.loc[peak_idx, "seasonal"]),
        xytext=(pd.Timestamp("2024-06-24"), s_max + 0.14 * s_span),
        fontsize=8.1,
        fontweight="bold",
        color="#92400E",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0),
    )
    s_2024_cny = df[df["holiday_event"] == "CNY"]
    s_2024_cny = s_2024_cny[s_2024_cny["ds_dt"].dt.year == 2024]
    if not s_2024_cny.empty:
        dip_idx = s_2024_cny["seasonal"].idxmin()
        ax.annotate(
            "CNY Dip",
            xy=(df.loc[dip_idx, "ds_dt"], df.loc[dip_idx, "seasonal"]),
            xytext=(pd.Timestamp("2024-04-29"), s_min - 0.16 * s_span),
            fontsize=8.1,
            fontweight="bold",
            color="#475569",
            ha="center",
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0),
        )

    # Panel 4: Residual + ±2.5σ MAD Bands + Shock Markers
    ax = axes[3]
    ax.axhline(median_r, color="#94A3B8", linewidth=0.9, zorder=1)
    ax.axhline(
        upper_band,
        color="#DC2626",
        linewidth=1.0,
        linestyle="--",
        alpha=0.85,
        label=f"+2.5σ MAD ({upper_band:+,.0f})",
    )
    ax.axhline(
        lower_band,
        color="#DC2626",
        linewidth=1.0,
        linestyle="--",
        alpha=0.85,
        label=f"-2.5σ MAD ({lower_band:+,.0f})",
    )
    ax.fill_between(dates, lower_band, upper_band, color="#FEE2E2", alpha=0.28, zorder=0)
    ax.vlines(dates, median_r, df["residual"], color="#64748B", linewidth=1.0, alpha=0.75, zorder=2)

    shocks = df[df["is_shock"]]
    if not shocks.empty:
        ax.scatter(
            shocks["ds_dt"],
            shocks["residual"],
            color="#DC2626",
            s=36,
            zorder=4,
            edgecolor="#FFFFFF",
            linewidth=0.6,
            label=f"Shock (|z| > 2.5, n={n_shocks})",
        )
    ax.set_ylabel("Residual\n(Units/wk)", fontsize=9.2, fontweight="bold", color="#1E293B")
    r_lim = max(
        abs(float(df["residual"].min())),
        abs(float(df["residual"].max())),
        abs(upper_band),
        abs(lower_band),
    ) * 1.24
    ax.set_ylim(-r_lim, r_lim * 1.18)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.9, ncol=3)

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(axis="y", labelsize=8.4, colors="#475569")

    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(axes[3].get_xticklabels(), rotation=25, ha="right", fontsize=8.4, color="#334155")

    fig.suptitle(
        "Portfolio STL Seasonality Decomposition & MAD Shock Detection (All 12 SKUs, Period = 52w)",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        (
            f"Robust STL (2023-01-09 to 2025-12-29, 156 Mondays) | "
            f"Seasonal Strength = {s_str:.2f} | Trend Strength = {t_str:.2f} | "
            f"MAD Shocks (|z| > 2.5): {n_shocks} weeks"
        ),
        ha="center",
        fontsize=8.6,
        color="#475569",
        style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.035, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def run_stl_analysis() -> int:
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv").sort_values("sku_id")
    demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")
    demand["holiday_event"] = demand["holiday_event"].fillna("None").astype(str)
    demand_meta = demand.merge(
        dim_sku[["sku_id", "category"]], on="sku_id", how="left"
    )

    frames: list[pd.DataFrame] = []
    for sku in dim_sku.itertuples(index=False):
        sku_id = str(sku.sku_id)
        category = str(sku.category)
        lane_id = str(sku.primary_lane_id)
        sub = demand_meta[demand_meta["sku_id"] == sku_id]
        frames.append(_decompose_single_series(sub, sku_id, category, lane_id))

    # Portfolio aggregate series ("ALL")
    port = (
        demand.groupby("ds", as_index=False)
        .agg(
            actual_units=("actual_units", "sum"),
            holiday_event=("holiday_event", lambda s: next((v for v in s if v != "None"), "None")),
        )
        .sort_values("ds")
        .reset_index(drop=True)
    )
    port_decomp = _decompose_single_series(port, "ALL", "Portfolio", "ALL")
    frames.append(port_decomp)

    full_df = pd.concat(frames, ignore_index=True)[OUTPUT_COLS]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED_DIR / "stl_decomposition.parquet"
    full_df.to_parquet(out_parquet, index=False)

    out_png = ASSETS_DIR / "stl_decomposition.png"
    _plot_portfolio_stl(port_decomp, out_png)

    # Summary printouts
    summary = (
        full_df.groupby(["sku_id", "category", "lane_id"], as_index=False)
        .agg(
            seasonal_strength=("seasonal_strength", "first"),
            trend_strength=("trend_strength", "first"),
            shocks=("is_shock", "sum"),
            spikes=("shock_direction", lambda s: int((s == "SPIKE").sum())),
            dips=("shock_direction", lambda s: int((s == "DIP").sum())),
        )
        .sort_values("sku_id")
    )
    print(f"Wrote {out_parquet} ({len(full_df):,} rows, {full_df['sku_id'].nunique()} series)")
    print(f"Chart saved: {out_png} ({out_png.stat().st_size:,} bytes)")
    print("\n=== STL Strength & Shock Summary ===")
    print(summary.to_string(index=False))

    top_shocks = (
        full_df[full_df["is_shock"]]
        .assign(abs_z=lambda d: d["modified_z"].abs())
        .sort_values("abs_z", ascending=False)
        .head(10)[["ds", "sku_id", "holiday_event", "residual", "modified_z", "shock_direction"]]
    )
    print(f"\n=== Top 10 Residual Shocks (Total across 13 series: {int(full_df['is_shock'].sum())}) ===")
    print(top_shocks.to_string(index=False))
    return 0


def main() -> int:
    return run_stl_analysis()


if __name__ == "__main__":
    raise SystemExit(main())
