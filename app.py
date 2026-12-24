"""Meridian Global Freight & Supply Co. — 5-Tab Executive Forecasting Dashboard.

Lightweight, zero-live-training Streamlit application reading pre-computed
Parquet artifacts in ``data/processed/`` for instant (< 2s) cloud boot.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.inventory_simulator import (
    compute_sku_inventory_policy,
    simulate_sawtooth_12w,
)
from src.metrics import (
    PSI_MODERATE_MAX,
    PSI_STABLE_MAX,
    cost_savings_vs_naive,
    forecast_bias,
    wape,
)

# ---------------------------------------------------------------------------
# Paths & Palette
# ---------------------------------------------------------------------------
RAW_DIR: Final[Path] = Path("data/raw")
PROCESSED_DIR: Final[Path] = Path("data/processed")
PDF_PATH: Final[Path] = Path("reports/weekly_drift_report.pdf")

NAVY: Final[str] = "#0F4C81"
TEAL: Final[str] = "#0D9488"
AMBER: Final[str] = "#D97706"
CRIMSON: Final[str] = "#DC2626"
SLATE: Final[str] = "#64748B"
TEXT_DARK: Final[str] = "#0F172A"
TEXT_MUTED: Final[str] = "#475569"
GRID_COLOR: Final[str] = "#E2E8F0"

st.set_page_config(
    page_title="Meridian Supply Chain & Freight Forecasting Engine",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Executive High-Contrast CSS (No Clipped Headers, No Truncated KPI Cards)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 3.5rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1420px;
      }
      .exec-header {
        background: linear-gradient(90deg, #0F4C81 0%, #155E75 100%);
        color: #FFFFFF;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1.1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
      }
      .exec-title {
        font-size: 1.45rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0;
        color: #FFFFFF;
      }
      .exec-sub {
        font-size: 0.85rem;
        color: #DBEAFE;
        margin: 0.2rem 0 0 0;
      }
      .fleet-badge {
        padding: 0.42rem 0.9rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        border: 1.5px solid;
        white-space: nowrap;
      }
      .badge-retrain { background: #FEE2E2; color: #991B1B; border-color: #DC2626; }
      .badge-monitor { background: #FEF3C7; color: #92400E; border-color: #D97706; }
      .badge-healthy { background: #CCFBF1; color: #115E59; border-color: #0D9488; }

      .kpi-card {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #0F4C81;
        border-radius: 8px;
        padding: 0.85rem 0.95rem;
        min-height: 104px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: visible !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .kpi-card.teal { border-top-color: #0D9488; }
      .kpi-card.amber { border-top-color: #D97706; }
      .kpi-card.crimson { border-top-color: #DC2626; }
      .kpi-card.slate { border-top-color: #64748B; }
      .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
        margin: 0;
        overflow: visible !important;
        text-overflow: unset !important;
        white-space: normal !important;
      }
      .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
        margin: 0.25rem 0 0.2rem 0;
        overflow: visible !important;
        text-overflow: unset !important;
        white-space: normal !important;
      }
      .kpi-delta {
        font-size: 0.76rem;
        color: #475569;
        margin: 0;
        overflow: visible !important;
        text-overflow: unset !important;
        white-space: normal !important;
      }
      .arb-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 4px solid #DC2626;
        border-radius: 6px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.55rem;
      }
      .arb-card.teal { border-left-color: #0D9488; }
      .arb-card.amber { border-left-color: #D97706; }
      .arb-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.2rem 0;
      }
      .arb-body {
        font-size: 0.79rem;
        color: #334155;
        margin: 0;
      }
      .sidebar-footer {
        font-size: 0.74rem;
        color: #475569;
        border-top: 1px solid #E2E8F0;
        padding-top: 0.7rem;
        margin-top: 0.8rem;
      }
      div[data-baseweb="tab-list"] {
        gap: 0.35rem;
      }
      button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.88rem !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(
    label: str, value: str, delta: str = "", accent: str = ""
) -> str:
    cls = f"kpi-card {accent}".strip()
    return (
        f"<div class='{cls}'>"
        f"<p class='kpi-label'>{label}</p>"
        f"<p class='kpi-value'>{value}</p>"
        f"<p class='kpi-delta'>{delta}</p>"
        f"</div>"
    )


def _apply_plotly_theme(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=48, r=24, t=82, b=46),
        font=dict(family="Inter, Arial, sans-serif", color=TEXT_DARK, size=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        title=dict(y=0.96, yanchor="top", x=0.0, xanchor="left"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.92)",
        ),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", tickfont=dict(color=TEXT_MUTED))
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor="#CBD5E1", tickfont=dict(color=TEXT_MUTED))
    return fig


# ---------------------------------------------------------------------------
# Cached Data Loaders (Zero Live Model Fitting)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_all_artifacts() -> dict[str, object]:
    dim_sku = pd.read_csv(RAW_DIR / "dim_sku.csv").sort_values("sku_id")
    dim_lane = pd.read_csv(RAW_DIR / "dim_trade_lane.csv").sort_values("lane_id")
    demand = pd.read_csv(RAW_DIR / "fact_weekly_demand.csv")
    demand["holiday_event"] = demand["holiday_event"].fillna("None").astype(str)
    freight = pd.read_csv(RAW_DIR / "fact_freight_rates.csv")

    bt_preds = pd.read_parquet(PROCESSED_DIR / "backtest_predictions.parquet")
    bt_sku = pd.read_parquet(PROCESSED_DIR / "backtest_metrics_sku.parquet")
    leaderboard = pd.read_parquet(PROCESSED_DIR / "model_leaderboard.parquet").sort_values("rank_by_cost")
    forward = pd.read_parquet(PROCESSED_DIR / "forward_forecasts.parquet")
    stl = pd.read_parquet(PROCESSED_DIR / "stl_decomposition.parquet")
    stl["holiday_event"] = stl["holiday_event"].fillna("None").astype(str)
    inv_baseline = pd.read_parquet(PROCESSED_DIR / "inventory_policy_baseline.parquet")
    freight_arb = pd.read_parquet(PROCESSED_DIR / "freight_arbitrage.parquet")
    lane_summary = pd.read_parquet(PROCESSED_DIR / "freight_lane_summary.parquet").sort_values("lane_id")
    drift_report = pd.read_parquet(PROCESSED_DIR / "drift_report.parquet").sort_values("sku_id")
    drift_summary = json.loads((PROCESSED_DIR / "drift_summary.json").read_text(encoding="utf-8"))

    return {
        "dim_sku": dim_sku,
        "dim_lane": dim_lane,
        "demand": demand,
        "freight": freight,
        "bt_preds": bt_preds,
        "bt_sku": bt_sku,
        "leaderboard": leaderboard,
        "forward": forward,
        "stl": stl,
        "inv_baseline": inv_baseline,
        "freight_arb": freight_arb,
        "lane_summary": lane_summary,
        "drift_report": drift_report,
        "drift_summary": drift_summary,
    }


def main() -> None:
    data = load_all_artifacts()
    dim_sku: pd.DataFrame = data["dim_sku"]
    dim_lane: pd.DataFrame = data["dim_lane"]
    demand: pd.DataFrame = data["demand"]
    bt_preds: pd.DataFrame = data["bt_preds"]
    bt_sku: pd.DataFrame = data["bt_sku"]
    leaderboard: pd.DataFrame = data["leaderboard"]
    forward: pd.DataFrame = data["forward"]
    stl: pd.DataFrame = data["stl"]
    freight_arb: pd.DataFrame = data["freight_arb"]
    lane_summary: pd.DataFrame = data["lane_summary"]
    drift_report: pd.DataFrame = data["drift_report"]
    drift_summary: dict = data["drift_summary"]

    as_of_date = str(drift_summary["as_of_date"])
    fleet_status = str(drift_summary["fleet_status"])

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    st.sidebar.markdown("## 🚢 Meridian Control Panel")
    st.sidebar.caption("Filter portfolio views across all 5 tabs")

    categories = ["All Categories"] + sorted(dim_sku["category"].unique().tolist())
    sel_cat = st.sidebar.selectbox("Product Category", categories, index=0)

    lanes = ["All Trade Lanes"] + [
        f"{r.lane_id} ({r.origin_port.split('(')[1].rstrip(')')}→{r.destination_port.split('(')[1].rstrip(')')})"
        for r in dim_lane.itertuples(index=False)
    ]
    sel_lane_label = st.sidebar.selectbox("EXIM Trade Lane", lanes, index=0)
    sel_lane_id = None if sel_lane_label == "All Trade Lanes" else sel_lane_label.split(" ")[0]

    filtered_sku_df = dim_sku.copy()
    if sel_cat != "All Categories":
        filtered_sku_df = filtered_sku_df[filtered_sku_df["category"] == sel_cat]
    if sel_lane_id is not None:
        filtered_sku_df = filtered_sku_df[filtered_sku_df["primary_lane_id"] == sel_lane_id]

    if filtered_sku_df.empty:
        st.warning(
            f"No SKUs match Category **'{sel_cat}'** and Lane **'{sel_lane_label}'**. "
            "Please adjust one of the sidebar filters."
        )
        st.stop()

    sku_options = ["All SKUs (Portfolio)"] + [
        f"{r.sku_id} — {r.sku_name}" for r in filtered_sku_df.itertuples(index=False)
    ]
    sel_sku_label = st.sidebar.selectbox("SKU Selection", sku_options, index=0)
    if sel_sku_label == "All SKUs (Portfolio)":
        active_skus = filtered_sku_df["sku_id"].tolist()
        is_portfolio_view = True
        view_title = (
            "All 12 SKUs (Portfolio)"
            if len(active_skus) == len(dim_sku)
            else f"{len(active_skus)} Filtered SKUs"
        )
    else:
        sku_pick = sel_sku_label.split(" — ")[0]
        active_skus = [sku_pick]
        is_portfolio_view = False
        view_title = sel_sku_label

    active_lanes = sorted(
        dim_sku[dim_sku["sku_id"].isin(active_skus)]["primary_lane_id"].unique().tolist()
    )

    st.sidebar.markdown("---")
    if PDF_PATH.exists():
        st.sidebar.download_button(
            label="📄 Download Weekly Drift Report (PDF)",
            data=PDF_PATH.read_bytes(),
            file_name=f"meridian_weekly_drift_report_{as_of_date}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    else:
        st.sidebar.info("Weekly PDF report not found in `reports/`.")

    st.sidebar.markdown(
        f"<div class='sidebar-footer'>"
        f"<b>Data Snapshot:</b> {as_of_date} | <b>Seed:</b> 42<br>"
        f"<b>Active Scope:</b> {len(active_skus)} SKU(s) · {len(active_lanes)} Lane(s)<br>"
        f"<b>Stack:</b> 100% Pre-Computed Parquet (&lt;2s boot)"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Top Executive Banner
    # ------------------------------------------------------------------
    badge_cls = {
        "RETRAIN_RECOMMENDED": "badge-retrain",
        "MONITOR": "badge-monitor",
        "HEALTHY": "badge-healthy",
    }.get(fleet_status, "badge-monitor")
    st.markdown(
        f"""
        <div class='exec-header'>
          <div>
            <p class='exec-title'>Meridian Global Freight &amp; Supply Co. — Demand Forecasting Engine</p>
            <p class='exec-sub'>Scope: {view_title} &nbsp;|&nbsp; 156 Historical Weeks + 12-Week Champion Forecast &nbsp;|&nbsp; Snapshot: {as_of_date}</p>
          </div>
          <span class='fleet-badge {badge_cls}'>FLEET: {fleet_status.replace('_', ' ')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Pre-filter core slices
    d_act = demand[demand["sku_id"].isin(active_skus)].copy()
    bt_act = bt_preds[bt_preds["sku_id"].isin(active_skus)].copy()
    bt_sku_act = bt_sku[bt_sku["sku_id"].isin(active_skus)].copy()
    fwd_act = forward[forward["sku_id"].isin(active_skus)].copy()
    drift_act = drift_report[drift_report["sku_id"].isin(active_skus)].copy()
    champ_map = (
        bt_sku_act[bt_sku_act["is_champion"]].set_index("sku_id")["model_name"].to_dict()
    )

    # ------------------------------------------------------------------
    # 5 Interactive Tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Executive Forecast Command",
            "2. Model Arena (Cost vs. RMSE)",
            "3. STL Seasonality & Shocks",
            "4. Safety Stock & ROP Simulator",
            "5. Freight Arbitrage & Drift",
        ]
    )

    # ==================================================================
    # TAB 1: EXECUTIVE FORECAST COMMAND
    # ==================================================================
    with tab1:
        # Champion-assembled OOS metrics across active scope
        bt_champ_rows = bt_act[bt_act["model_name"] == bt_act["sku_id"].map(champ_map)]
        bt_naive_rows = bt_act[bt_act["model_name"] == "Seasonal_Naive"]

        c_wape = wape(bt_champ_rows["actual_units"], bt_champ_rows["y_pred"])
        c_bias = forecast_bias(bt_champ_rows["actual_units"], bt_champ_rows["y_pred"])
        c_cost = float(bt_champ_rows["asymmetric_cost_usd"].sum())
        n_cost = float(bt_naive_rows["asymmetric_cost_usd"].sum())
        sav_24w, sav_pct = cost_savings_vs_naive(c_cost, n_cost)
        annualized_sav = sav_24w * (52.0 / 24.0)
        n_retrain_act = int((drift_act["drift_status"] == "RETRAIN_RECOMMENDED").sum())
        avg_lt_days = float(
            d_act[pd.to_datetime(d_act["ds"]) > pd.to_datetime(as_of_date) - pd.Timedelta(weeks=52)][
                "effective_lead_time_days"
            ].mean()
        )

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(
                render_kpi_card(
                    "Champion WAPE",
                    f"{c_wape:.2%}",
                    f"SKU champions (24w OOS)",
                    "teal",
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    "Forecast Bias",
                    f"{c_bias:+.2%}",
                    "Balanced vs. expedite cost",
                    "navy",
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                render_kpi_card(
                    "Annualized Cost Savings",
                    f"${annualized_sav:,.0f}",
                    f"{sav_pct:.1%} vs. Naive (24w×52/24)",
                    "teal",
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                render_kpi_card(
                    "Active Drift Alerts",
                    f"{n_retrain_act} Retrain",
                    f"of {len(drift_act)} SKU(s) in scope",
                    "crimson" if n_retrain_act > 0 else "teal",
                ),
                unsafe_allow_html=True,
            )
        with k5:
            st.markdown(
                render_kpi_card(
                    "Avg Effective Lead Time",
                    f"{avg_lt_days:.1f} days",
                    "Trailing 52w (transit + dwell)",
                    "amber",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        # Historical + 12-week Forward Plotly Chart with 80% / 95% bands
        hist_agg = (
            d_act.groupby("ds", as_index=False)["actual_units"]
            .sum()
            .sort_values("ds")
        )
        fwd_agg = (
            fwd_act.groupby("ds", as_index=False)[
                ["y_hat", "y_lower_80", "y_upper_80", "y_lower_95", "y_upper_95"]
            ]
            .sum()
            .sort_values("ds")
        )

        # Stitch last historical point onto forward line for seamless visual transition
        last_h = hist_agg.iloc[-1]
        stitch_ds = [last_h["ds"]] + fwd_agg["ds"].tolist()
        stitch_yh = [last_h["actual_units"]] + fwd_agg["y_hat"].tolist()

        fig1 = go.Figure()
        # Q3 2025 Port Shock highlight (staggered bottom label to prevent overlap)
        fig1.add_vrect(
            x0="2025-07-07",
            x1="2025-09-08",
            fillcolor="rgba(220, 38, 38, 0.08)",
            line_width=0,
            annotation_text="Q3 '25 Shock",
            annotation_position="bottom left",
            annotation_font=dict(size=10, color="#991B1B"),
        )
        # Q4 2025 Peak shading (top label safely separated)
        fig1.add_vrect(
            x0="2025-09-29",
            x1="2025-12-15",
            fillcolor="rgba(217, 119, 6, 0.09)",
            line_width=0,
            annotation_text="Q4 Peak",
            annotation_position="top left",
            annotation_font=dict(size=10, color="#92400E"),
        )
        # 2025 CNY callout anchored inside lower plot area (never touches legend)
        fig1.add_vline(x="2025-01-27", line_dash="dot", line_color="#64748B", line_width=1.2)
        fig1.add_annotation(
            x="2025-01-27",
            y=0.06,
            yref="paper",
            text="CNY '25",
            showarrow=False,
            xshift=-26,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(size=10, color="#475569"),
        )

        # 95% confidence ribbon
        fig1.add_trace(
            go.Scatter(
                x=fwd_agg["ds"].tolist() + fwd_agg["ds"].tolist()[::-1],
                y=fwd_agg["y_upper_95"].tolist() + fwd_agg["y_lower_95"].tolist()[::-1],
                fill="toself",
                fillcolor="rgba(13, 148, 136, 0.14)",
                line=dict(color="rgba(0,0,0,0)"),
                name="95% Prediction Band",
                hoverinfo="skip",
            )
        )
        # 80% confidence ribbon
        fig1.add_trace(
            go.Scatter(
                x=fwd_agg["ds"].tolist() + fwd_agg["ds"].tolist()[::-1],
                y=fwd_agg["y_upper_80"].tolist() + fwd_agg["y_lower_80"].tolist()[::-1],
                fill="toself",
                fillcolor="rgba(13, 148, 136, 0.28)",
                line=dict(color="rgba(0,0,0,0)"),
                name="80% Prediction Band",
                hoverinfo="skip",
            )
        )
        # Historical line
        fig1.add_trace(
            go.Scatter(
                x=hist_agg["ds"],
                y=hist_agg["actual_units"],
                mode="lines",
                line=dict(color=NAVY, width=2.2),
                name="Historical Actuals (156w)",
                hovertemplate="Week: %{x}<br>Actual: %{y:,.0f} units<extra></extra>",
            )
        )
        # Forward forecast line
        fig1.add_trace(
            go.Scatter(
                x=stitch_ds,
                y=stitch_yh,
                mode="lines+markers",
                line=dict(color=TEAL, width=2.4, dash="dash"),
                marker=dict(size=5, color=TEAL),
                name="12w Champion Forecast",
                hovertemplate="Week: %{x}<br>Forecast: %{y:,.1f} units<extra></extra>",
            )
        )
        fig1.update_layout(
            title=dict(
                text=f"Weekly Demand History & 12-Week Champion Forecast — {view_title}",
                x=0.0,
                font=dict(size=15, color=TEXT_DARK),
            ),
            yaxis_title="Units / Week",
            xaxis_title="Week Start (Monday)",
        )
        st.plotly_chart(_apply_plotly_theme(fig1, height=430), width="stretch")

        st.subheader("SKU Executive Summary")
        sku_summary = (
            filtered_sku_df[["sku_id", "sku_name", "category", "primary_lane_id"]]
            .merge(
                bt_sku_act[bt_sku_act["is_champion"]][
                    ["sku_id", "model_name", "wape", "bias", "asymmetric_cost_usd", "cost_savings_vs_naive_pct"]
                ],
                on="sku_id",
                how="left",
            )
            .merge(drift_act[["sku_id", "drift_status"]], on="sku_id", how="left")
            .rename(
                columns={
                    "sku_id": "SKU",
                    "sku_name": "Product",
                    "category": "Category",
                    "primary_lane_id": "Lane",
                    "model_name": "Champion Model",
                    "wape": "OOS WAPE",
                    "bias": "OOS Bias",
                    "asymmetric_cost_usd": "OOS Cost ($)",
                    "cost_savings_vs_naive_pct": "Savings vs Naive",
                    "drift_status": "Drift Status",
                }
            )
        )
        sku_summary["Champion Model"] = sku_summary["Champion Model"].str.replace("_", " ", regex=False)
        st.dataframe(
            sku_summary.style.format(
                {
                    "OOS WAPE": "{:.2%}",
                    "OOS Bias": "{:+.2%}",
                    "OOS Cost ($)": "${:,.0f}",
                    "Savings vs Naive": "{:+.1%}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

    # ==================================================================
    # TAB 2: MODEL ARENA (COST VS. RMSE)
    # ==================================================================
    with tab2:
        st.subheader("Portfolio Backtest Leaderboard (3 Expanding-Window Folds, 24 OOS Weeks)")
        lb_disp = leaderboard[
            [
                "model_name",
                "wape",
                "bias",
                "rmse",
                "asymmetric_cost_usd",
                "cost_savings_vs_naive_usd",
                "cost_savings_vs_naive_pct",
                "champions_won_count",
                "convergence_rate",
                "rank_by_cost",
                "rank_by_rmse",
            ]
        ].copy()
        lb_disp["model_name"] = lb_disp["model_name"].str.replace("_", " ", regex=False)
        lb_disp.columns = [
            "Model",
            "WAPE",
            "Bias",
            "RMSE",
            "Cost ($)",
            "Savings ($)",
            "Sav. (%)",
            "Wins",
            "Conv.",
            "Cost #",
            "RMSE #",
        ]
        st.dataframe(
            lb_disp.style.format(
                {
                    "WAPE": "{:.2%}",
                    "Bias": "{:+.2%}",
                    "RMSE (Units)": "{:.2f}",
                    "Asymmetric Cost ($)": "${:,.2f}",
                    "Savings vs Naive ($)": "${:,.2f}",
                    "Savings (%)": "{:+.1%}",
                    "Conv. Rate": "{:.1%}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

        st.info(
            "**Why Asymmetric Cost Beats RMSE:** Under a **3.19×–4.00×** stockout-expedite-to-holding ratio, "
            "**SARIMA** wins symmetric **RMSE (#1: 43.28 units)**, yet **Prophet** wins **Business-Weighted Asymmetric Cost (#1: $29,010 — saving $32,899 / 53.1% vs. Seasonal Naive)** because slight under-forecasting costs far more than holding extra cover."
        )

        lb_plot = leaderboard.sort_values("asymmetric_cost_usd", ascending=False).copy()
        m_labels = [m.replace("_", " ") for m in lb_plot["model_name"]]
        bar_colors = [
            TEAL if int(r.rank_by_cost) == 1 else (AMBER if int(r.rank_by_rmse) == 1 else (SLATE if r.model_name == "Seasonal_Naive" else NAVY))
            for r in lb_plot.itertuples(index=False)
        ]

        fig2 = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Asymmetric Business Cost ($K) — Primary Metric",
                "Symmetric Technical Error — RMSE (Units)",
            ),
            horizontal_spacing=0.10,
        )
        fig2.add_trace(
            go.Bar(
                x=m_labels,
                y=lb_plot["asymmetric_cost_usd"] / 1000.0,
                marker_color=bar_colors,
                text=[f"${v/1000:.1f}K<br>(#{r})" for v, r in zip(lb_plot["asymmetric_cost_usd"], lb_plot["rank_by_cost"])],
                textposition="outside",
                showlegend=False,
                hovertemplate="%{x}<br>Cost: $%{y:.2f}K<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig2.add_trace(
            go.Bar(
                x=m_labels,
                y=lb_plot["rmse"],
                marker_color=bar_colors,
                text=[
                    f"{v:.1f}<br>(#{r}{' *' if r != rc else ''})"
                    for v, r, rc in zip(lb_plot["rmse"], lb_plot["rank_by_rmse"], lb_plot["rank_by_cost"])
                ],
                textposition="outside",
                showlegend=False,
                hovertemplate="%{x}<br>RMSE: %{y:.2f} units<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig2.update_yaxes(range=[0, float(lb_plot["asymmetric_cost_usd"].max() / 1000.0) * 1.25], title_text="Cost ($K)", row=1, col=1)
        fig2.update_yaxes(range=[0, float(lb_plot["rmse"].max()) * 1.25], title_text="RMSE (Units)", row=1, col=2)
        fig2.update_layout(title_text="Asymmetric Cost vs. RMSE Rank Reversal (* indicates rank divergence)")
        st.plotly_chart(_apply_plotly_theme(fig2, height=400), width="stretch")

        c_left, c_right = st.columns([1.25, 1.0])
        with c_left:
            st.markdown("#### Per-SKU Champion Matrix (Filtered Scope)")
            pivot_cost = bt_sku_act.pivot(
                index="sku_id", columns="model_name", values="asymmetric_cost_usd"
            ).reset_index()
            pivot_cost["Champion"] = pivot_cost["sku_id"].map(champ_map).str.replace("_", " ", regex=False)
            num_cols = [c for c in ["Prophet", "SARIMA", "XGBoost", "Seasonal_Naive"] if c in pivot_cost.columns]
            st.dataframe(
                pivot_cost[["sku_id"] + num_cols + ["Champion"]].style.format(
                    {c: "${:,.0f}" for c in num_cols}
                ),
                hide_index=True,
                width="stretch",
            )
        with c_right:
            st.markdown("#### Fold-Level Asymmetric Cost ($)")
            fold_agg = (
                bt_act.groupby(["fold_id", "model_name"], as_index=False)["asymmetric_cost_usd"].sum()
            )
            fig_fold = go.Figure()
            for mname, col in [("Prophet", TEAL), ("SARIMA", AMBER), ("XGBoost", NAVY), ("Seasonal_Naive", SLATE)]:
                fm = fold_agg[fold_agg["model_name"] == mname].sort_values("fold_id")
                fig_fold.add_trace(
                    go.Bar(
                        x=[f"Fold {int(f)}" for f in fm["fold_id"]],
                        y=fm["asymmetric_cost_usd"],
                        name=mname.replace("_", " "),
                        marker_color=col,
                    )
                )
            fig_fold.update_layout(barmode="group", yaxis_title="Asymmetric Cost ($)")
            st.plotly_chart(_apply_plotly_theme(fig_fold, height=320), width="stretch")

    # ==================================================================
    # TAB 3: STL SEASONALITY & SHOCKS
    # ==================================================================
    with tab3:
        stl_key = "ALL" if is_portfolio_view and len(active_skus) == len(dim_sku) else active_skus[0]
        if is_portfolio_view and len(active_skus) != len(dim_sku):
            # Aggregate filtered SKUs cleanly from pre-computed STL components
            stl_sub = (
                stl[stl["sku_id"].isin(active_skus)]
                .groupby("ds", as_index=False)[["observed", "trend", "seasonal", "residual"]]
                .sum()
                .sort_values("ds")
                .reset_index(drop=True)
            )
            med_r = float(np.median(stl_sub["residual"]))
            sd_r = float(np.std(stl_sub["residual"], ddof=1))
            mad_r = float(np.median(np.abs(stl_sub["residual"] - med_r)))
            rob_sig = 1.4826 * mad_r if (1.4826 * mad_r >= 0.15 * sd_r) else sd_r
            stl_sub["modified_z"] = (stl_sub["residual"] - med_r) / max(rob_sig, 1e-9)
            stl_sub["is_shock"] = stl_sub["modified_z"].abs() > 2.5
            s_denom = float(np.var(stl_sub["seasonal"] + stl_sub["residual"], ddof=1))
            t_denom = float(np.var(stl_sub["trend"] + stl_sub["residual"], ddof=1))
            s_str = float(np.clip(1.0 - np.var(stl_sub["residual"], ddof=1) / max(s_denom, 1e-9), 0.0, 1.0))
            t_str = float(np.clip(1.0 - np.var(stl_sub["residual"], ddof=1) / max(t_denom, 1e-9), 0.0, 1.0))
            stl_label = f"{len(active_skus)} Filtered SKUs (Aggregated)"
        else:
            stl_sub = stl[stl["sku_id"] == stl_key].sort_values("ds").reset_index(drop=True)
            med_r = float(np.median(stl_sub["residual"]))
            sd_r = float(np.std(stl_sub["residual"], ddof=1))
            mad_r = float(stl_sub["mad"].iloc[0])
            rob_sig = 1.4826 * mad_r if (1.4826 * mad_r >= 0.15 * sd_r) else sd_r
            s_str = float(stl_sub["seasonal_strength"].iloc[0])
            t_str = float(stl_sub["trend_strength"].iloc[0])
            stl_label = "Portfolio (All 12 SKUs)" if stl_key == "ALL" else stl_key

        n_shocks = int(stl_sub["is_shock"].sum())
        up_band = med_r + 2.5 * rob_sig
        lo_band = med_r - 2.5 * rob_sig

        sk1, sk2, sk3, sk4 = st.columns(4)
        with sk1:
            st.markdown(render_kpi_card("Series Selected", stl_label, "STL period = 52w (robust)", "navy"), unsafe_allow_html=True)
        with sk2:
            st.markdown(render_kpi_card("Seasonal Strength", f"{s_str:.2f}", "Wang–Smith–Hyndman [0–1]", "amber"), unsafe_allow_html=True)
        with sk3:
            st.markdown(render_kpi_card("Trend Strength", f"{t_str:.2f}", "Wang–Smith–Hyndman [0–1]", "teal"), unsafe_allow_html=True)
        with sk4:
            st.markdown(render_kpi_card("Detected Shocks", f"{n_shocks} weeks", "|modified Z| > 2.5 MAD", "crimson" if n_shocks > 0 else "teal"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        fig3 = make_subplots(
            rows=4,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.045,
            subplot_titles=("Observed Weekly Demand", "Trend Component", "Seasonal Component (52-Week Cycle)", "Residual & MAD Shock Detector (±2.5σ)"),
        )
        fig3.add_trace(go.Scatter(x=stl_sub["ds"], y=stl_sub["observed"], line=dict(color=NAVY, width=1.9), name="Observed"), row=1, col=1)
        fig3.add_trace(go.Scatter(x=stl_sub["ds"], y=stl_sub["trend"], line=dict(color=TEAL, width=2.2), name="Trend"), row=2, col=1)
        fig3.add_trace(go.Scatter(x=stl_sub["ds"], y=stl_sub["seasonal"], line=dict(color=AMBER, width=1.9), name="Seasonal"), row=3, col=1)
        fig3.add_hline(y=0, line_color=SLATE, line_width=0.9, row=3, col=1)

        # Residual bars + dashed ±2.5σ bands + shock scatter
        fig3.add_trace(
            go.Bar(x=stl_sub["ds"], y=stl_sub["residual"], marker_color="rgba(100,116,139,0.55)", name="Residual"),
            row=4,
            col=1,
        )
        fig3.add_hline(y=up_band, line_dash="dash", line_color=CRIMSON, line_width=1.2, row=4, col=1)
        fig3.add_hline(y=lo_band, line_dash="dash", line_color=CRIMSON, line_width=1.2, row=4, col=1)
        shk_df = stl_sub[stl_sub["is_shock"]]
        if not shk_df.empty:
            fig3.add_trace(
                go.Scatter(
                    x=shk_df["ds"],
                    y=shk_df["residual"],
                    mode="markers",
                    marker=dict(color=CRIMSON, size=8, line=dict(color="#FFFFFF", width=1)),
                    name="MAD Shock (|z|>2.5)",
                    hovertemplate="Week: %{x}<br>Residual: %{y:,.1f}<br>Z: %{customdata:.2f}<extra></extra>",
                    customdata=shk_df["modified_z"],
                ),
                row=4,
                col=1,
            )
        fig3.update_layout(
            height=680,
            showlegend=True,
            margin=dict(l=52, r=24, t=58, b=42),
        )
        st.plotly_chart(_apply_plotly_theme(fig3, height=680), width="stretch")

    # ==================================================================
    # TAB 4: SAFETY STOCK, ROP & WORKING CAPITAL SIMULATOR
    # ==================================================================
    with tab4:
        st.markdown("#### Interactive Inventory Policy Controls")
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            csl_pct = st.slider(
                "Target Cycle Service Level (%)",
                min_value=85.0,
                max_value=99.5,
                value=95.0,
                step=0.5,
                key="sim_csl",
            )
        with sc2:
            lt_shock = st.slider(
                "Port Dwell / Lead-Time Shock (+days)",
                min_value=0,
                max_value=21,
                value=0,
                step=1,
                key="sim_lt_shock",
            )
        with sc3:
            demand_surge_pct = st.slider(
                "Demand Surge Scenario (%)",
                min_value=-20,
                max_value=40,
                value=0,
                step=5,
                key="sim_demand_surge",
            )
        with sc4:
            cost_ratio = st.slider(
                "Stockout-to-Holding Cost Ratio (×)",
                min_value=1.5,
                max_value=6.0,
                value=3.5,
                step=0.25,
                key="sim_cost_ratio",
            )

        csl = csl_pct / 100.0
        demand_mult = 1.0 + (demand_surge_pct / 100.0)

        # Compute live policy for active scope (aggregate portfolio or selected SKU)
        trailing = demand[
            demand["sku_id"].isin(active_skus)
            & (pd.to_datetime(demand["ds"]) > pd.to_datetime(as_of_date) - pd.Timedelta(weeks=52))
        ]
        sku_meta_act = dim_sku[dim_sku["sku_id"].isin(active_skus)]

        sim_pol_list = []
        for s_row in sku_meta_act.itertuples(index=False):
            sub_t = trailing[trailing["sku_id"] == s_row.sku_id]
            adj_avg_d = float(sub_t["actual_units"].mean()) * demand_mult
            adj_sig_d = float(sub_t["actual_units"].std(ddof=1)) * demand_mult
            adj_avg_lt = float(sub_t["effective_lead_time_days"].mean()) + float(lt_shock)
            sig_lt = float(sub_t["effective_lead_time_days"].std(ddof=1))
            adj_exp = float(s_row.weekly_holding_cost_usd) * float(cost_ratio)
            p = compute_sku_inventory_policy(
                avg_d_w=adj_avg_d,
                sigma_d_w=adj_sig_d,
                avg_lt_days=adj_avg_lt,
                sigma_lt_days=sig_lt,
                service_level=csl,
                unit_cost_usd=float(s_row.unit_cost_usd),
                weekly_holding_cost_usd=float(s_row.weekly_holding_cost_usd),
                ordering_cost_usd=float(s_row.ordering_cost_usd),
                stockout_expedite_cost_usd=adj_exp,
            )
            sim_pol_list.append(p)

        tot_ss = sum(p["safety_stock_units"] for p in sim_pol_list)
        tot_rop = sum(p["rop_units_ceil"] for p in sim_pol_list)
        tot_eoq = sum(p["eoq_units_ceil"] for p in sim_pol_list)
        tot_wc = sum(p["working_capital_usd"] for p in sim_pol_list)
        tot_wc_delta = sum(p["working_capital_vs_naive_usd"] for p in sim_pol_list)
        stockout_risk = 1.0 - csl

        ik1, ik2, ik3, ik4, ik5, ik6 = st.columns(6)
        with ik1:
            st.markdown(render_kpi_card("Optimal Safety Stock", f"{tot_ss:,.0f}", "units (stochastic)", "teal"), unsafe_allow_html=True)
        with ik2:
            st.markdown(render_kpi_card("Reorder Point (ROP)", f"{tot_rop:,.0f}", "units (ceil trigger)", "navy"), unsafe_allow_html=True)
        with ik3:
            st.markdown(render_kpi_card("Optimal EOQ", f"{tot_eoq:,.0f}", "units / order batch", "slate"), unsafe_allow_html=True)
        with ik4:
            st.markdown(render_kpi_card("Working Capital", f"${tot_wc:,.0f}", "SS + EOQ/2 valued", "amber"), unsafe_allow_html=True)
        with ik5:
            st.markdown(render_kpi_card("Stockout Risk", f"{stockout_risk:.1%}", f"1 - CSL ({csl_pct:.1f}%)", "crimson" if stockout_risk > 0.08 else "teal"), unsafe_allow_html=True)
        with ik6:
            st.markdown(render_kpi_card("vs. 14d Naive Cover", f"${tot_wc_delta:+,.0f}", "Working capital delta", "teal" if tot_wc_delta <= 0 else "crimson"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

        # Sawtooth 12-week simulation using 12-week forward champion forecast
        fwd_agg_sim = fwd_act.groupby("ds", as_index=False)["y_hat"].sum().sort_values("ds")
        base_avg_lt = float(trailing["effective_lead_time_days"].mean())
        base_sig_lt = float(trailing["effective_lead_time_days"].std(ddof=1))
        initial_on_hand = tot_rop + (tot_eoq * 0.45)

        sim_df = simulate_sawtooth_12w(
            forecast_series=fwd_agg_sim["y_hat"].to_numpy(dtype=np.float64),
            initial_on_hand=initial_on_hand,
            rop_units=tot_rop,
            eoq_units=tot_eoq,
            avg_lt_days=base_avg_lt,
            sigma_lt_days=base_sig_lt,
            demand_multiplier=demand_mult,
            lt_shock_days=float(lt_shock),
            safety_stock_units=tot_ss,
            start_dates=fwd_agg_sim["ds"].tolist(),
            seed=42,
        )

        fig4 = go.Figure()
        fig4.add_trace(
            go.Scatter(
                x=sim_df["ds"],
                y=sim_df["ending_on_hand"],
                mode="lines+markers",
                line=dict(color=NAVY, width=2.6),
                marker=dict(size=7, color=NAVY),
                name="Ending On-Hand (Units)",
                hovertemplate="Week: %{x}<br>On-Hand: %{y:,.0f}<extra></extra>",
            )
        )
        fig4.add_trace(
            go.Scatter(
                x=sim_df["ds"],
                y=sim_df["rop_units"],
                mode="lines",
                line=dict(color=AMBER, width=2.0, dash="dash"),
                name="Reorder Point (ROP)",
            )
        )
        fig4.add_trace(
            go.Scatter(
                x=sim_df["ds"],
                y=sim_df["safety_stock_units"],
                mode="lines",
                line=dict(color=TEAL, width=1.8, dash="dot"),
                name="Safety Stock Floor",
            )
        )
        orders = sim_df[sim_df["order_placed_flag"] == 1]
        if not orders.empty:
            fig4.add_trace(
                go.Scatter(
                    x=orders["ds"],
                    y=orders["ending_on_hand"],
                    mode="markers",
                    marker=dict(symbol="triangle-up", size=12, color=TEAL, line=dict(color="#FFFFFF", width=1)),
                    name="Order Triggered (EOQ)",
                    hovertemplate="Order Week: %{x}<br>Order Qty: %{customdata:,.0f}<extra></extra>",
                    customdata=orders["order_qty"],
                )
            )
        stockouts = sim_df[sim_df["stockout_units"] > 0]
        if not stockouts.empty:
            fig4.add_trace(
                go.Scatter(
                    x=stockouts["ds"],
                    y=stockouts["ending_on_hand"],
                    mode="markers",
                    marker=dict(symbol="diamond", size=11, color=CRIMSON, line=dict(color="#FFFFFF", width=1)),
                    name="Stockout Event",
                    hovertemplate="Stockout Week: %{x}<br>Shortfall: %{customdata:,.0f} units<extra></extra>",
                    customdata=stockouts["stockout_units"],
                )
            )

        fig4.update_layout(
            title=dict(
                text=(
                    f"12-Week Inventory Sawtooth Simulation — {view_title} "
                    f"(CSL {csl_pct:.1f}%, LT Shock +{lt_shock}d, Demand {demand_surge_pct:+d}%)"
                ),
                x=0.0,
                font=dict(size=14.5, color=TEXT_DARK),
            ),
            yaxis_title="Inventory Units",
            xaxis_title="Forward Week Start (Monday)",
        )
        st.plotly_chart(_apply_plotly_theme(fig4, height=410), width="stretch")

        total_so = float(sim_df["stockout_units"].sum())
        st.caption(
            f"Simulated 12-week total stockouts: **{total_so:,.1f} units** | "
            f"Replenishment orders triggered: **{int(sim_df['order_placed_flag'].sum())}** | "
            f"Peak in-transit pipeline: **{float(sim_df['in_transit_units'].max()):,.0f} units**"
        )

    # ==================================================================
    # TAB 5: FREIGHT TRADE-LANE ARBITRAGE & DRIFT MONITOR
    # ==================================================================
    with tab5:
        st.subheader("6-Lane EXIM Freight Arbitrage (Ocean FCL vs. LCL vs. Air-Bridge)")
        ls_act = lane_summary[lane_summary["lane_id"].isin(active_lanes)].copy()

        ls_disp = ls_act[
            [
                "lane_id",
                "region_pair",
                "q3_2025_peak_dwell_days",
                "q3_2025_avg_demurrage_usd_per_feu",
                "avg_tlc_ocean_fcl",
                "avg_tlc_ocean_lcl",
                "avg_tlc_air",
                "air_bridge_windows_q3_2025",
                "air_bridge_windows_total",
                "est_arbitrage_savings_usd",
            ]
        ].copy()
        ls_disp.columns = [
            "Lane",
            "Region",
            "Q3 Dwell (d)",
            "Q3 Dem/FEU",
            "FCL TLC",
            "LCL TLC",
            "Air TLC",
            "Air Q3",
            "Air Tot",
            "Savings ($)",
        ]
        st.dataframe(
            ls_disp.style.format(
                {
                    "Q3 Dwell (d)": "{:.2f}",
                    "Q3 Dem/FEU": "${:,.0f}",
                    "FCL TLC": "${:.2f}",
                    "LCL TLC": "${:.2f}",
                    "Air TLC": "${:.2f}",
                    "Savings ($)": "${:,.0f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )

        fa_c1, fa_c2 = st.columns([1.25, 1.0])
        with fa_c1:
            fig_dem = go.Figure()
            colors_dem = [
                CRIMSON if v > 500 else SLATE
                for v in ls_act["q3_2025_avg_demurrage_usd_per_feu"]
            ]
            fig_dem.add_trace(
                go.Bar(
                    x=ls_act["lane_id"],
                    y=ls_act["q3_2025_avg_demurrage_usd_per_feu"],
                    marker_color=colors_dem,
                    text=[f"${v:,.0f}" for v in ls_act["q3_2025_avg_demurrage_usd_per_feu"]],
                    textposition="outside",
                    name="Avg Demurrage / FEU",
                )
            )
            fig_dem.update_layout(
                title_text="Q3 2025 Congestion Hotspots — Avg Demurrage ($ / FEU)",
                yaxis_title="USD / FEU",
                yaxis_range=[0, max(float(ls_act["q3_2025_avg_demurrage_usd_per_feu"].max()), 100.0) * 1.25],
            )
            st.plotly_chart(_apply_plotly_theme(fig_dem, height=340), width="stretch")

        with fa_c2:
            st.markdown("#### Mode-Shift Arbitrage Recommendations")
            top_lanes = ls_act.sort_values("est_arbitrage_savings_usd", ascending=False).head(3)
            for r in top_lanes.itertuples(index=False):
                card_cls = "arb-card" if float(r.q3_2025_avg_demurrage_usd_per_feu) > 500 else ("arb-card amber" if int(r.air_bridge_windows_total) > 0 else "arb-card teal")
                st.markdown(
                    f"<div class='{card_cls}'>"
                    f"<p class='arb-title'>{r.lane_id} ({r.region_pair}) — ${float(r.est_arbitrage_savings_usd):,.0f} upside</p>"
                    f"<p class='arb-body'>{r.top_recommended_action}. Peak Q3 dwell: <b>{float(r.q3_2025_peak_dwell_days):.1f}d</b> | "
                    f"Air-Bridge windows: <b>{int(r.air_bridge_windows_q3_2025)}</b> Q3 / <b>{int(r.air_bridge_windows_total)}</b> total.</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.subheader("Live Statistical Drift Monitor (PSI, Out-of-Sample KS-Test & 4w SLA)")

        dr_disp = drift_act[
            [
                "sku_id",
                "lane_id",
                "champion_model",
                "psi_demand",
                "psi_freight",
                "ks_pvalue",
                "rolling_4w_wape",
                "rolling_4w_bias",
                "drift_status",
            ]
        ].copy()
        dr_disp["champion_model"] = dr_disp["champion_model"].str.replace("_", " ", regex=False)
        dr_disp["drift_status"] = dr_disp["drift_status"].str.replace("_RECOMMENDED", "", regex=False)
        dr_disp.columns = [
            "SKU",
            "Lane",
            "Champion",
            "PSI Dem",
            "PSI Frt",
            "KS p",
            "WAPE",
            "Bias",
            "Status",
        ]

        d_left, d_right = st.columns([1.52, 0.90])
        with d_left:
            st.dataframe(
                dr_disp.style.format(
                    {
                        "PSI Dem": "{:.2f}",
                        "PSI Frt": "{:.2f}",
                        "KS p": "{:.3f}",
                        "WAPE": "{:.1%}",
                        "Bias": "{:+.1%}",
                    }
                ),
                hide_index=True,
                width="stretch",
                height=460,
            )
            st.caption(
                f"Cohort 10-bin YoY Demand PSI: Drifted SKUs = **{drift_summary['cohort_psi_10bin_drift_skus']:.3f}** "
                f"vs. Stable SKUs = **{drift_summary['cohort_psi_10bin_stable_skus']:.3f}** "
                f"| Baseline: `{drift_summary['baseline_window']}` | Current: `{drift_summary['current_window']}`"
            )
        with d_right:
            dr_plot = drift_act.sort_values("psi_demand", ascending=True)
            d_colors = [
                CRIMSON if s == "RETRAIN_RECOMMENDED" else (AMBER if s == "MONITOR" else TEAL)
                for s in dr_plot["drift_status"]
            ]
            fig_psi = go.Figure()
            fig_psi.add_trace(
                go.Bar(
                    y=dr_plot["sku_id"],
                    x=dr_plot["psi_demand"],
                    orientation="h",
                    marker_color=d_colors,
                    text=[f"{v:.2f}" for v in dr_plot["psi_demand"]],
                    textposition="outside",
                    hovertemplate="%{y}<br>PSI Demand: %{x:.3f}<extra></extra>",
                )
            )
            fig_psi.add_vline(x=PSI_STABLE_MAX, line_dash="dash", line_color=AMBER, line_width=1.4)
            fig_psi.add_vline(x=PSI_MODERATE_MAX, line_dash="dash", line_color=CRIMSON, line_width=1.4)
            fig_psi.update_layout(
                title_text="Demand PSI by SKU (0.10 & 0.25 Thresholds)",
                xaxis_title="YoY-Deseasonalized Demand PSI",
                xaxis_range=[0, max(float(dr_plot["psi_demand"].max()), 0.35) * 1.25],
            )
            st.plotly_chart(_apply_plotly_theme(fig_psi, height=460), width="stretch")


if __name__ == "__main__":
    main()
