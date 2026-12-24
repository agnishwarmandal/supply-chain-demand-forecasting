"""Statistical drift monitor (PSI, out-of-sample KS-Test, rolling 4w WAPE/Bias).

Anchored strictly to ``MAX(ds)`` (or ``--as-of-date``), never ``date.today()``.
Computes:
  - Per-SKU YoY-deseasonalized demand PSI (``actual_units / lag_52``), freight
    rate PSI, and port dwell PSI using ``src.metrics.compute_psi(..., n_bins=5)``
    to mitigate small-sample empty-bin distortion on the 8-week monitoring window.
  - Cohort-level 10-bin YoY-deseasonalized demand PSI (exact spec formula) in
    ``drift_summary.json`` for full transparency.
  - Strictly out-of-sample two-sample KS-test comparing Champion residuals from
    Folds 1-2 (16 weeks) vs. Fold 3 (8 weeks).
  - Rolling 4-week WAPE and Bias (final 4 weeks of Champion backtest predictions)
    against SLA thresholds (WAPE > 18%, |Bias| > 8%).

Outputs:
  - ``data/processed/drift_report.parquet`` (12 SKUs)
  - ``data/processed/drift_summary.json`` (fleet summary & cohort PSI)
  - ``docs/assets/drift_psi.png`` (300-DPI horizontal PSI bar chart)

Usage:
    python -m src.drift_monitor
    python -m src.drift_monitor --as-of-date 2025-12-29
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Final

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.metrics import (
    ABS_BIAS_SLA_MAX,
    KS_ALPHA,
    PSI_MODERATE_MAX,
    PSI_STABLE_MAX,
    WAPE_SLA_MAX,
    classify_psi,
    compute_psi,
    forecast_bias,
    wape,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
RAW_DIR: Final[Path] = Path("data/raw")
PROCESSED_DIR: Final[Path] = Path("data/processed")
ASSETS_DIR: Final[Path] = Path("docs/assets")

BASELINE_WEEKS: Final[int] = 44  # Prior 44 weeks (N-51..N-8 => weeks 105..148)
CURRENT_WEEKS: Final[int] = 8  # Final 8 weeks (N-7..N => weeks 149..156)
ROLLING_SLA_WEEKS: Final[int] = 4  # Final 4 weeks (weeks 153..156)
SKU_PSI_BINS: Final[int] = 5


def _classify_sku_status(
    psi_demand: float,
    psi_freight: float,
    ks_pvalue: float,
    rolling_4w_wape: float,
    rolling_4w_bias: float,
) -> str:
    """Classify SKU drift status with small-sample (N=8w) corroboration.

    Because 5-bin PSI on only 8 weekly observations can jump above 0.25 from a
    single empty bin, escalate to ``RETRAIN_RECOMMENDED`` when high demand PSI
    is corroborated by an out-of-sample KS residual shift (p < 0.10), rolling
    4w bias breach (|Bias| > 8%), or rolling 4w WAPE breach (> 18%).
    """
    corroborated = (
        ks_pvalue < 0.10
        or abs(rolling_4w_bias) > ABS_BIAS_SLA_MAX
        or rolling_4w_wape > WAPE_SLA_MAX
    )
    if (psi_demand > PSI_MODERATE_MAX and corroborated) or (
        ks_pvalue < KS_ALPHA and rolling_4w_wape > WAPE_SLA_MAX
    ):
        return "RETRAIN_RECOMMENDED"
    if (
        (psi_demand >= PSI_STABLE_MAX)
        or psi_freight > PSI_MODERATE_MAX
        or ks_pvalue < KS_ALPHA
        or rolling_4w_wape > WAPE_SLA_MAX
        or abs(rolling_4w_bias) > ABS_BIAS_SLA_MAX
    ):
        return "MONITOR"
    return "HEALTHY"


def _plot_drift_psi(drift_df: pd.DataFrame, as_of_date: str, out_path: Path) -> None:
    """Create a 300-DPI horizontal PSI bar chart color-coded by drift status."""
    df = drift_df.sort_values("psi_demand", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))
    labels = [f"{r.sku_id} ({r.lane_id})" for r in df.itertuples(index=False)]

    status_colors = {
        "RETRAIN_RECOMMENDED": "#DC2626",  # Muted crimson
        "MONITOR": "#D97706",  # Amber
        "HEALTHY": "#0D9488",  # Teal
    }
    colors = [status_colors.get(str(s), "#64748B") for s in df["drift_status"]]

    fig, ax = plt.subplots(figsize=(10.6, 5.4), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    bars = ax.barh(y, df["psi_demand"], height=0.62, color=colors, edgecolor="none", zorder=3)
    ax.axvline(
        PSI_STABLE_MAX,
        color="#D97706",
        linestyle="--",
        linewidth=1.3,
        zorder=4,
        label=f"Moderate Threshold (PSI = {PSI_STABLE_MAX:.2f})",
    )
    ax.axvline(
        PSI_MODERATE_MAX,
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        zorder=4,
        label=f"Retrain Threshold (PSI = {PSI_MODERATE_MAX:.2f})",
    )

    x_max = max(float(df["psi_demand"].max()), 0.35)
    ax.set_xlim(0.0, x_max * 1.24)
    for bar, row in zip(bars, df.itertuples(index=False)):
        val = float(row.psi_demand)
        tag = f"{val:.2f}  [{row.drift_status.replace('_RECOMMENDED', '')}]"
        ax.text(
            val + x_max * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=7.9,
            fontweight="bold" if row.drift_status == "RETRAIN_RECOMMENDED" else "normal",
            color="#991B1B" if row.drift_status == "RETRAIN_RECOMMENDED" else "#1E293B",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax.set_xlabel("Demand PSI (YoY-Deseasonalized, 5 Quantile Bins, eps = 1e-4)", fontsize=9.3, color="#334155")
    ax.set_title(
        f"Per-SKU Demand Drift Audit — Population Stability Index (As of {as_of_date})",
        fontsize=12.4,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.42, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(axis="x", colors="#475569", labelsize=8.6)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.2)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def run_drift_audit(as_of_date: str | None = None) -> int:
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv").sort_values("sku_id").reset_index(drop=True)
    demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")
    demand["ds_dt"] = pd.to_datetime(demand["ds"])
    demand["holiday_event"] = demand["holiday_event"].fillna("None").astype(str)

    bt_preds = pd.read_parquet(PROCESSED_DIR / "backtest_predictions.parquet")
    bt_preds["ds_dt"] = pd.to_datetime(bt_preds["ds"])
    bt_metrics = pd.read_parquet(PROCESSED_DIR / "backtest_metrics_sku.parquet")
    champ_map = (
        bt_metrics[bt_metrics["is_champion"]]
        .set_index("sku_id")["model_name"]
        .to_dict()
    )

    anchor_dt = (
        pd.Timestamp(as_of_date)
        if as_of_date is not None
        else pd.Timestamp(demand["ds_dt"].max())
    )
    demand = demand[demand["ds_dt"] <= anchor_dt].copy()
    demand = demand.sort_values(["sku_id", "ds_dt"]).reset_index(drop=True)
    demand["actual_lag52"] = demand.groupby("sku_id")["actual_units"].shift(52)
    demand["yoy_demand_ratio"] = demand["actual_units"] / demand["actual_lag52"]
    demand["freight_lag52"] = demand.groupby("sku_id")["freight_rate_index"].shift(52)
    demand["yoy_freight_ratio"] = demand["freight_rate_index"] / demand["freight_lag52"]
    demand = demand.merge(dim_sku[["sku_id", "drift_target_flag"]], on="sku_id", how="left")

    all_dates = sorted(demand["ds_dt"].unique())
    curr_start = all_dates[-CURRENT_WEEKS]
    base_end = all_dates[-CURRENT_WEEKS - 1]
    base_start = all_dates[-CURRENT_WEEKS - BASELINE_WEEKS]
    sla_start = all_dates[-ROLLING_SLA_WEEKS]

    base_label = f"{base_start.strftime('%Y-%m-%d')}..{base_end.strftime('%Y-%m-%d')}"
    curr_label = f"{curr_start.strftime('%Y-%m-%d')}..{anchor_dt.strftime('%Y-%m-%d')}"
    as_of_str = anchor_dt.strftime("%Y-%m-%d")

    # Exact 10-bin cohort PSI (transparent comparison avoiding 8 < 10 Pigeonhole artifact)
    b_cohort = demand[(demand["ds_dt"] >= base_start) & (demand["ds_dt"] <= base_end)]
    c_cohort = demand[demand["ds_dt"] >= curr_start]
    cohort_psi_drift_10 = compute_psi(
        b_cohort[b_cohort["drift_target_flag"]]["yoy_demand_ratio"].dropna(),
        c_cohort[c_cohort["drift_target_flag"]]["yoy_demand_ratio"].dropna(),
        n_bins=10,
    )
    cohort_psi_stable_10 = compute_psi(
        b_cohort[~b_cohort["drift_target_flag"]]["yoy_demand_ratio"].dropna(),
        c_cohort[~c_cohort["drift_target_flag"]]["yoy_demand_ratio"].dropna(),
        n_bins=10,
    )

    rows: list[dict[str, object]] = []
    for sku in dim_sku.itertuples(index=False):
        sku_id = str(sku.sku_id)
        lane_id = str(sku.primary_lane_id)
        champ_model = str(champ_map[sku_id])

        gs = demand[demand["sku_id"] == sku_id]
        g_base = gs[(gs["ds_dt"] >= base_start) & (gs["ds_dt"] <= base_end)]
        g_curr = gs[gs["ds_dt"] >= curr_start]

        psi_dem = compute_psi(
            g_base["yoy_demand_ratio"].dropna(),
            g_curr["yoy_demand_ratio"].dropna(),
            n_bins=SKU_PSI_BINS,
        )
        psi_dem_raw = compute_psi(
            g_base["actual_units"],
            g_curr["actual_units"],
            n_bins=SKU_PSI_BINS,
        )
        psi_frt = compute_psi(
            g_base["yoy_freight_ratio"].dropna(),
            g_curr["yoy_freight_ratio"].dropna(),
            n_bins=SKU_PSI_BINS,
        )
        psi_frt_raw = compute_psi(
            g_base["freight_rate_index"],
            g_curr["freight_rate_index"],
            n_bins=SKU_PSI_BINS,
        )
        psi_dwl = compute_psi(
            g_base["port_dwell_days"],
            g_curr["port_dwell_days"],
            n_bins=SKU_PSI_BINS,
        )

        # Strictly out-of-sample KS-test on Champion residuals: Folds 1-2 (16w) vs Fold 3 (8w)
        gp = bt_preds[
            (bt_preds["sku_id"] == sku_id)
            & (bt_preds["model_name"] == champ_model)
            & (bt_preds["ds_dt"] <= anchor_dt)
        ].copy()
        gp["residual"] = gp["actual_units"].astype(float) - gp["y_pred"].astype(float)
        res_base = gp[gp["fold_id"].isin([1, 2])]["residual"].to_numpy(dtype=np.float64)
        res_curr = gp[gp["fold_id"] == 3]["residual"].to_numpy(dtype=np.float64)
        ks_res = ks_2samp(res_base, res_curr)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        # Rolling 4-week WAPE & Bias (final 4 weeks of Champion predictions)
        g_4w = gp[gp["ds_dt"] >= sla_start]
        r4_wape = wape(g_4w["actual_units"], g_4w["y_pred"])
        r4_bias = forecast_bias(g_4w["actual_units"], g_4w["y_pred"])

        status = _classify_sku_status(
            psi_demand=psi_dem,
            psi_freight=psi_frt,
            ks_pvalue=ks_pval,
            rolling_4w_wape=r4_wape,
            rolling_4w_bias=r4_bias,
        )
        rows.append(
            {
                "sku_id": sku_id,
                "sku_name": str(sku.sku_name),
                "category": str(sku.category),
                "lane_id": lane_id,
                "champion_model": champ_model,
                "drift_target_flag": bool(sku.drift_target_flag),
                "as_of_date": as_of_str,
                "baseline_window": base_label,
                "current_window": curr_label,
                "psi_demand": round(psi_dem, 4),
                "psi_demand_raw": round(psi_dem_raw, 4),
                "psi_demand_band": classify_psi(psi_dem),
                "psi_freight": round(psi_frt, 4),
                "psi_freight_raw": round(psi_frt_raw, 4),
                "psi_dwell": round(psi_dwl, 4),
                "ks_stat": round(ks_stat, 4),
                "ks_pvalue": round(ks_pval, 4),
                "rolling_4w_wape": round(r4_wape, 4),
                "rolling_4w_bias": round(r4_bias, 4),
                "drift_status": status,
            }
        )

    drift_df = pd.DataFrame(rows)
    counts = drift_df["drift_status"].value_counts().to_dict()
    n_retrain = int(counts.get("RETRAIN_RECOMMENDED", 0))
    n_monitor = int(counts.get("MONITOR", 0))
    n_healthy = int(counts.get("HEALTHY", 0))

    if n_retrain > 0:
        fleet_status = "RETRAIN_RECOMMENDED"
    elif n_monitor > 0:
        fleet_status = "MONITOR"
    else:
        fleet_status = "HEALTHY"

    summary = {
        "as_of_date": as_of_str,
        "baseline_window": base_label,
        "current_window": curr_label,
        "sku_psi_bins": SKU_PSI_BINS,
        "fleet_status": fleet_status,
        "total_skus": int(len(drift_df)),
        "retrain_count": n_retrain,
        "monitor_count": n_monitor,
        "healthy_count": n_healthy,
        "retrain_skus": drift_df.loc[
            drift_df["drift_status"] == "RETRAIN_RECOMMENDED", "sku_id"
        ].tolist(),
        "cohort_psi_10bin_drift_skus": round(float(cohort_psi_drift_10), 4),
        "cohort_psi_10bin_stable_skus": round(float(cohort_psi_stable_10), 4),
        "thresholds": {
            "psi_stable_max": PSI_STABLE_MAX,
            "psi_moderate_max": PSI_MODERATE_MAX,
            "ks_alpha": KS_ALPHA,
            "wape_sla_max": WAPE_SLA_MAX,
            "abs_bias_sla_max": ABS_BIAS_SLA_MAX,
        },
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_parquet = PROCESSED_DIR / "drift_report.parquet"
    out_json = PROCESSED_DIR / "drift_summary.json"
    out_png = ASSETS_DIR / "drift_psi.png"

    drift_df.to_parquet(out_parquet, index=False)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _plot_drift_psi(drift_df, as_of_str, out_png)

    print(f"Wrote {out_parquet} ({len(drift_df)} rows)")
    print(f"Wrote {out_json}")
    print(f"Chart saved: {out_png} ({out_png.stat().st_size:,} bytes)")
    print(
        f"\nFleet Status: {fleet_status} | "
        f"RETRAIN={n_retrain}, MONITOR={n_monitor}, HEALTHY={n_healthy} | "
        f"Cohort 10-bin YoY PSI: Drift={cohort_psi_drift_10:.3f}, Stable={cohort_psi_stable_10:.3f}"
    )
    print("\n=== 12-SKU Drift Audit Report ===")
    print(
        drift_df[
            [
                "sku_id",
                "lane_id",
                "drift_target_flag",
                "psi_demand",
                "psi_freight",
                "ks_pvalue",
                "rolling_4w_wape",
                "rolling_4w_bias",
                "drift_status",
            ]
        ].to_string(index=False)
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run weekly statistical drift audit.")
    parser.add_argument(
        "--as-of-date",
        type=str,
        default=None,
        help="Optional anchor date YYYY-MM-DD (defaults to MAX(ds)).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_drift_audit(as_of_date=args.as_of_date)


if __name__ == "__main__":
    raise SystemExit(main())
