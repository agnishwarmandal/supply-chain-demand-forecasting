"""Automated 3-page boardroom-styled executive PDF report generator.

Compiles ``reports/weekly_drift_report.pdf`` purely in Python using ReportLab
and pre-rendered high-DPI Matplotlib PNGs (no headless browser required):
  - Page 1: Executive Summary KPI Strip, Fleet Health Banner, Model Leaderboard
            & embedded ``model_arena.png``.
  - Page 2: Statistical Drift Audit Table, embedded ``drift_psi.png`` & legend.
  - Page 3: 6-Lane Freight Arbitrage Table, embedded ``freight_arbitrage.png``
            & dynamically generated Top 3 Prioritized Operational Actions.

Usage:
    python -m src.generate_drift_pdf
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Paths & Corporate Palette
# ---------------------------------------------------------------------------
PROCESSED_DIR: Final[Path] = Path("data/processed")
ASSETS_DIR: Final[Path] = Path("docs/assets")
REPORTS_DIR: Final[Path] = Path("reports")

NAVY = colors.HexColor("#0F4C81")
SLATE_DARK = colors.HexColor("#0F172A")
SLATE_TEXT = colors.HexColor("#334155")
SLATE_MUTED = colors.HexColor("#64748B")
BORDER_GRAY = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F8FAFC")
TEAL = colors.HexColor("#0D9488")
TEAL_BG = colors.HexColor("#CCFBF1")
AMBER = colors.HexColor("#B45309")
AMBER_BG = colors.HexColor("#FEF3C7")
RED = colors.HexColor("#B91C1C")
RED_BG = colors.HexColor("#FEE2E2")
WHITE = colors.white

MARGIN: Final[float] = 0.52 * inch
PAGE_W, PAGE_H = letter
CONTENT_W: Final[float] = PAGE_W - 2.0 * MARGIN


def _status_colors(status: str) -> tuple[colors.Color, colors.Color]:
    if status == "RETRAIN_RECOMMENDED":
        return RED, RED_BG
    if status == "MONITOR":
        return AMBER, AMBER_BG
    return TEAL, TEAL_BG


def _make_styles() -> dict[str, ParagraphStyle]:
    return {
        "banner_title": ParagraphStyle(
            "banner_title",
            fontName="Helvetica-Bold",
            fontSize=15.5,
            leading=19,
            textColor=WHITE,
            alignment=TA_LEFT,
        ),
        "banner_sub": ParagraphStyle(
            "banner_sub",
            fontName="Helvetica",
            fontSize=8.6,
            leading=11.5,
            textColor=colors.HexColor("#DBEAFE"),
            alignment=TA_LEFT,
        ),
        "section_h": ParagraphStyle(
            "section_h",
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=14,
            textColor=SLATE_DARK,
            spaceBefore=6,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body",
            fontName="Helvetica",
            fontSize=8.1,
            leading=11,
            textColor=SLATE_TEXT,
        ),
        "body_small": ParagraphStyle(
            "body_small",
            fontName="Helvetica",
            fontSize=7.4,
            leading=10,
            textColor=SLATE_MUTED,
        ),
        "kpi_label": ParagraphStyle(
            "kpi_label",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9.2,
            textColor=SLATE_MUTED,
            alignment=TA_CENTER,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val",
            fontName="Helvetica-Bold",
            fontSize=14.0,
            leading=17,
            textColor=NAVY,
            alignment=TA_CENTER,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub",
            fontName="Helvetica",
            fontSize=7.0,
            leading=9,
            textColor=SLATE_TEXT,
            alignment=TA_CENTER,
        ),
        "tbl_hdr": ParagraphStyle(
            "tbl_hdr",
            fontName="Helvetica-Bold",
            fontSize=7.2,
            leading=9,
            textColor=WHITE,
            alignment=TA_CENTER,
        ),
        "tbl_cell": ParagraphStyle(
            "tbl_cell",
            fontName="Helvetica",
            fontSize=7.1,
            leading=9,
            textColor=SLATE_DARK,
            alignment=TA_CENTER,
        ),
        "tbl_cell_l": ParagraphStyle(
            "tbl_cell_l",
            fontName="Helvetica",
            fontSize=7.1,
            leading=9,
            textColor=SLATE_DARK,
            alignment=TA_LEFT,
        ),
        "badge": ParagraphStyle(
            "badge",
            fontName="Helvetica-Bold",
            fontSize=8.0,
            leading=10,
            alignment=TA_CENTER,
        ),
        "action_item": ParagraphStyle(
            "action_item",
            fontName="Helvetica",
            fontSize=7.9,
            leading=10.8,
            textColor=SLATE_DARK,
        ),
        "footer": ParagraphStyle(
            "footer",
            fontName="Helvetica",
            fontSize=6.9,
            leading=8.5,
            textColor=SLATE_MUTED,
            alignment=TA_RIGHT,
        ),
    }


def _header_banner(
    title: str,
    subtitle: str,
    badge_text: str,
    badge_fg: colors.Color,
    badge_bg: colors.Color,
    styles: dict[str, ParagraphStyle],
) -> Table:
    badge_style = ParagraphStyle(
        "badge_dyn", parent=styles["badge"], textColor=badge_fg
    )
    badge_tbl = Table(
        [[Paragraph(badge_text, badge_style)]],
        colWidths=[1.85 * inch],
        rowHeights=[0.38 * inch],
    )
    badge_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), badge_bg),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, -1), 0.75, badge_fg),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    banner = Table(
        [
            [
                [Paragraph(title, styles["banner_title"]), Paragraph(subtitle, styles["banner_sub"])],
                badge_tbl,
            ]
        ],
        colWidths=[CONTENT_W - 2.05 * inch, 2.05 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                ("LEFTPADDING", (0, 0), (0, 0), 12),
                ("RIGHTPADDING", (1, 0), (1, 0), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return banner


def _scaled_image(path: Path, max_w: float, max_h: float) -> Image:
    img = Image(str(path))
    ratio = min(max_w / float(img.imageWidth), max_h / float(img.imageHeight))
    img.drawWidth = float(img.imageWidth) * ratio
    img.drawHeight = float(img.imageHeight) * ratio
    img.hAlign = "CENTER"
    return img


def _page_footer(page_num: int, as_of_date: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    return Paragraph(
        f"Meridian Global Freight &amp; Supply Co.  |  Snapshot Anchor: {as_of_date}  |  Page {page_num} of 3",
        styles["footer"],
    )


def _build_pdf(out_path: Path) -> None:
    styles = _make_styles()

    leaderboard = pd.read_parquet(PROCESSED_DIR / "model_leaderboard.parquet").sort_values("rank_by_cost")
    drift_df = pd.read_parquet(PROCESSED_DIR / "drift_report.parquet").sort_values("sku_id")
    lane_summary = pd.read_parquet(PROCESSED_DIR / "freight_lane_summary.parquet").sort_values("lane_id")
    inv_baseline = pd.read_parquet(PROCESSED_DIR / "inventory_policy_baseline.parquet")
    inv_95 = inv_baseline[inv_baseline["is_default_csl"]]
    wc_freed_usd = abs(float(inv_95["working_capital_vs_naive_usd"].sum()))
    drift_summary = json.loads((PROCESSED_DIR / "drift_summary.json").read_text(encoding="utf-8"))

    as_of_date = str(drift_summary["as_of_date"])
    fleet_status = str(drift_summary["fleet_status"])
    badge_fg, badge_bg = _status_colors(fleet_status)

    champ = leaderboard.iloc[0]
    champ_wape = float(champ["wape"])
    champ_bias = float(champ["bias"])
    sav_usd = float(champ["cost_savings_vs_naive_usd"])
    sav_pct = float(champ["cost_savings_vs_naive_pct"])
    n_retrain = int(drift_summary["retrain_count"])
    n_monitor = int(drift_summary["monitor_count"])

    story: list[object] = []

    # =====================================================================
    # PAGE 1: EXECUTIVE SUMMARY
    # =====================================================================
    story.append(
        _header_banner(
            "Meridian Global Freight &amp; Supply Co.",
            f"Weekly Forecast Accuracy, Drift Audit &amp; Freight Arbitrage Report  |  As of {as_of_date}",
            fleet_status.replace("_", " "),
            badge_fg,
            badge_bg,
            styles,
        )
    )
    story.append(Spacer(1, 0.16 * inch))

    # 4-Card KPI Strip
    kpi_data = [
        ("CHAMPION WAPE", f"{champ_wape:.2%}", f"{str(champ['model_name']).replace('_', ' ')} (24w OOS)"),
        ("FORECAST BIAS", f"{champ_bias:+.2%}", "Balanced vs. 3.2–4.0× expedite"),
        ("COST SAVINGS VS. NAIVE", f"${sav_usd:,.0f}", f"{sav_pct:.1%} lower over 24w OOS"),
        ("ACTIVE DRIFT ALERTS", f"{n_retrain} Retrain", f"{n_monitor} Monitor / {int(drift_summary['healthy_count'])} Healthy"),
    ]
    kpi_cells = []
    for lbl, val, sub in kpi_data:
        kpi_cells.append(
            [
                Paragraph(lbl, styles["kpi_label"]),
                Spacer(1, 2),
                Paragraph(val, styles["kpi_val"]),
                Spacer(1, 2),
                Paragraph(sub, styles["kpi_sub"]),
            ]
        )
    kpi_tbl = Table([kpi_cells], colWidths=[CONTENT_W / 4.0] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ROW_ALT),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER_GRAY),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.16 * inch))

    story.append(Paragraph("Champion Model Arena Leaderboard (3 Expanding-Window Folds, 12 SKUs)", styles["section_h"]))
    lb_headers = [
        "Model",
        "WAPE",
        "Bias",
        "RMSE",
        "Asymmetric\nCost ($)",
        "Savings vs.\nNaive ($)",
        "Savings\n(%)",
        "SKU\nWins",
        "Rank\n(Cost / RMSE)",
    ]
    lb_rows = [[Paragraph(h, styles["tbl_hdr"]) for h in lb_headers]]
    for r in leaderboard.itertuples(index=False):
        lb_rows.append(
            [
                Paragraph(str(r.model_name).replace("_", " "), styles["tbl_cell_l"]),
                Paragraph(f"{float(r.wape):.2%}", styles["tbl_cell"]),
                Paragraph(f"{float(r.bias):+.2%}", styles["tbl_cell"]),
                Paragraph(f"{float(r.rmse):.2f}", styles["tbl_cell"]),
                Paragraph(f"${float(r.asymmetric_cost_usd):,.0f}", styles["tbl_cell"]),
                Paragraph(f"${float(r.cost_savings_vs_naive_usd):,.0f}", styles["tbl_cell"]),
                Paragraph(f"{float(r.cost_savings_vs_naive_pct):+.1%}", styles["tbl_cell"]),
                Paragraph(f"{int(r.champions_won_count)}", styles["tbl_cell"]),
                Paragraph(f"#{int(r.rank_by_cost)} / #{int(r.rank_by_rmse)}", styles["tbl_cell"]),
            ]
        )
    lb_widths = [
        CONTENT_W * 0.16,
        CONTENT_W * 0.09,
        CONTENT_W * 0.09,
        CONTENT_W * 0.09,
        CONTENT_W * 0.13,
        CONTENT_W * 0.13,
        CONTENT_W * 0.10,
        CONTENT_W * 0.07,
        CONTENT_W * 0.14,
    ]
    lb_tbl = Table(lb_rows, colWidths=lb_widths, repeatRows=1)
    lb_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BACKGROUND", (0, 1), (-1, 1), TEAL_BG),
    ]
    for i in range(2, len(lb_rows)):
        if i % 2 == 0:
            lb_style.append(("BACKGROUND", (0, i), (-1, i), ROW_ALT))
    lb_tbl.setStyle(TableStyle(lb_style))
    story.append(lb_tbl)
    story.append(Spacer(1, 0.14 * inch))

    story.append(
        Paragraph(
            f"<b>Executive Takeaway:</b> Evaluating models on Business-Weighted Asymmetric Cost "
            f"(3.19×–4.00× expedite-to-holding ratio) saves <b>${sav_usd:,.0f} ({sav_pct:.1%})</b> "
            f"over 24 out-of-sample weeks vs. Seasonal Naive (~<b>${sav_usd * (52.0 / 24.0):,.0f}</b> annualized). "
            f"Standard RMSE selects <b>SARIMA (#1 RMSE)</b>, whereas Asymmetric Cost selects "
            f"<b>Prophet (#1 Cost)</b> — demonstrating why error metrics must match supply-chain economics.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.18 * inch))
    story.append(_scaled_image(ASSETS_DIR / "model_arena.png", max_w=CONTENT_W, max_h=3.25 * inch))
    story.append(Spacer(1, 0.25 * inch))
    story.append(_page_footer(1, as_of_date, styles))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 2: STATISTICAL DRIFT AUDIT
    # =====================================================================
    story.append(
        _header_banner(
            "Statistical Drift Audit — PSI &amp; KS-Test",
            f"Baseline: {drift_summary['baseline_window']} (44w)  |  Current: {drift_summary['current_window']} (8w)",
            f"{n_retrain} RETRAIN FLAGS",
            badge_fg,
            badge_bg,
            styles,
        )
    )
    story.append(Spacer(1, 0.14 * inch))

    dr_headers = [
        "SKU",
        "Lane",
        "Champion",
        "PSI\nDemand",
        "PSI\nFreight",
        "KS\np-value",
        "4w\nWAPE",
        "4w\nBias",
        "Status",
    ]
    dr_rows = [[Paragraph(h, styles["tbl_hdr"]) for h in dr_headers]]
    dr_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
    ]
    for idx, r in enumerate(drift_df.itertuples(index=False), start=1):
        fg, bg = _status_colors(str(r.drift_status))
        st_lbl = str(r.drift_status).replace("_RECOMMENDED", "")
        st_style = ParagraphStyle(f"st_{idx}", parent=styles["tbl_cell"], fontName="Helvetica-Bold", textColor=fg)
        dr_rows.append(
            [
                Paragraph(str(r.sku_id), styles["tbl_cell"]),
                Paragraph(str(r.lane_id), styles["tbl_cell"]),
                Paragraph(str(r.champion_model).replace("_", " "), styles["tbl_cell"]),
                Paragraph(f"{float(r.psi_demand):.3f}", styles["tbl_cell"]),
                Paragraph(f"{float(r.psi_freight):.3f}", styles["tbl_cell"]),
                Paragraph(f"{float(r.ks_pvalue):.3f}", styles["tbl_cell"]),
                Paragraph(f"{float(r.rolling_4w_wape):.1%}", styles["tbl_cell"]),
                Paragraph(f"{float(r.rolling_4w_bias):+.1%}", styles["tbl_cell"]),
                Paragraph(st_lbl, st_style),
            ]
        )
        if idx % 2 == 0:
            dr_style.append(("BACKGROUND", (0, idx), (-2, idx), ROW_ALT))
        dr_style.append(("BACKGROUND", (-1, idx), (-1, idx), bg))

    dr_widths = [
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.14,
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.16,
    ]
    dr_tbl = Table(dr_rows, colWidths=dr_widths, repeatRows=1)
    dr_tbl.setStyle(TableStyle(dr_style))
    story.append(dr_tbl)
    story.append(Spacer(1, 0.14 * inch))

    story.append(_scaled_image(ASSETS_DIR / "drift_psi.png", max_w=CONTENT_W, max_h=3.65 * inch))
    story.append(Spacer(1, 0.12 * inch))

    story.append(
        Paragraph(
            f"<b>Governance Thresholds &amp; Methodology:</b> "
            f"Per-SKU PSI uses YoY-deseasonalized demand (<i>actual / lag_52</i>) over <b>{drift_summary['sku_psi_bins']} quantile bins</b> "
            f"(<i>eps = 1e-4</i>) to prevent small-sample empty-bin distortion on the 8-week monitoring window. "
            f"For full transparency, exact <b>10-bin cohort YoY PSI</b> is <b>{drift_summary['cohort_psi_10bin_drift_skus']:.3f}</b> "
            f"(3 regime-shifted SKUs) vs. <b>{drift_summary['cohort_psi_10bin_stable_skus']:.3f}</b> (9 stable SKUs). "
            f"KS-Test compares strictly out-of-sample Champion residuals from <b>Folds 1–2 (16w)</b> vs. <b>Fold 3 (8w)</b>. "
            f"Rules: <b>RETRAIN</b> if demand PSI &gt; 0.25 corroborated by KS p &lt; 0.10, |4w Bias| &gt; 8%, or 4w WAPE &gt; 18% "
            f"(or KS p &lt; 0.05 &amp; 4w WAPE &gt; 18%); "
            f"<b>MONITOR</b> if PSI ≥ 0.10, YoY freight PSI &gt; 0.25, KS p &lt; 0.05, 4w WAPE &gt; 18%, or |4w Bias| &gt; 8%.",
            styles["body_small"],
        )
    )
    story.append(Spacer(1, 0.20 * inch))
    story.append(_page_footer(2, as_of_date, styles))
    story.append(PageBreak())

    # =====================================================================
    # PAGE 3: FREIGHT ARBITRAGE & OPERATIONAL ACTIONS
    # =====================================================================
    story.append(
        _header_banner(
            "Freight Trade-Lane Arbitrage &amp; Action Plan",
            f"6 International EXIM Lanes  |  Ocean FCL vs. LCL vs. Air-Bridge  |  Snapshot: {as_of_date}",
            "ACTION REQUIRED",
            AMBER,
            AMBER_BG,
            styles,
        )
    )
    story.append(Spacer(1, 0.14 * inch))

    ln_headers = [
        "Lane",
        "Corridor",
        "Q3 '25\nPeak Dwell",
        "Q3 '25 Avg\nDem/FEU",
        "Avg FCL\nTLC",
        "Avg LCL\nTLC",
        "Avg Air\nTLC",
        "Air-Bridge\nQ3 / Total",
        "Est. Savings\n($)",
    ]
    ln_rows = [[Paragraph(h, styles["tbl_hdr"]) for h in ln_headers]]
    ln_style = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    for idx, r in enumerate(lane_summary.itertuples(index=False), start=1):
        orig_code = str(r.origin_port).split("(")[1].rstrip(")")
        dest_code = str(r.destination_port).split("(")[1].rstrip(")")
        ln_rows.append(
            [
                Paragraph(str(r.lane_id), styles["tbl_cell"]),
                Paragraph(f"{orig_code} → {dest_code}", styles["tbl_cell"]),
                Paragraph(f"{float(r.q3_2025_peak_dwell_days):.1f}d", styles["tbl_cell"]),
                Paragraph(f"${float(r.q3_2025_avg_demurrage_usd_per_feu):,.0f}", styles["tbl_cell"]),
                Paragraph(f"${float(r.avg_tlc_ocean_fcl):.2f}", styles["tbl_cell"]),
                Paragraph(f"${float(r.avg_tlc_ocean_lcl):.2f}", styles["tbl_cell"]),
                Paragraph(f"${float(r.avg_tlc_air):.2f}", styles["tbl_cell"]),
                Paragraph(f"{int(r.air_bridge_windows_q3_2025)} / {int(r.air_bridge_windows_total)}", styles["tbl_cell"]),
                Paragraph(f"${float(r.est_arbitrage_savings_usd):,.0f}", styles["tbl_cell"]),
            ]
        )
        if float(r.q3_2025_avg_demurrage_usd_per_feu) > 500.0:
            ln_style.append(("BACKGROUND", (0, idx), (-1, idx), RED_BG))
        elif idx % 2 == 0:
            ln_style.append(("BACKGROUND", (0, idx), (-1, idx), ROW_ALT))

    ln_widths = [
        CONTENT_W * 0.10,
        CONTENT_W * 0.14,
        CONTENT_W * 0.10,
        CONTENT_W * 0.11,
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.10,
        CONTENT_W * 0.11,
        CONTENT_W * 0.14,
    ]
    ln_tbl = Table(ln_rows, colWidths=ln_widths, repeatRows=1)
    ln_tbl.setStyle(TableStyle(ln_style))
    story.append(ln_tbl)
    story.append(Spacer(1, 0.14 * inch))

    story.append(_scaled_image(ASSETS_DIR / "freight_arbitrage.png", max_w=CONTENT_W, max_h=3.15 * inch))
    story.append(Spacer(1, 0.14 * inch))

    # Dynamic Top 3 Prioritized Operational Actions
    retrain_skus = ", ".join(drift_summary["retrain_skus"][:5])
    if len(drift_summary["retrain_skus"]) > 5:
        retrain_skus += f" (+{len(drift_summary['retrain_skus']) - 5} more)"
    hotspot_lanes = lane_summary.sort_values("q3_2025_avg_demurrage_usd_per_feu", ascending=False).head(2)
    h1, h2 = hotspot_lanes.iloc[0], hotspot_lanes.iloc[1]
    top_air_lane = lane_summary.sort_values("est_arbitrage_savings_usd", ascending=False).iloc[0]

    actions = [
        (
            "1. HIGH — Trigger Model Retraining &amp; Bias Review",
            f"Retrain {n_retrain} flagged SKU(s) [{retrain_skus}] showing significant YoY demand PSI (&gt; 0.25) or "
            f"out-of-sample KS residual shift. Re-anchor Prophet/XGBoost hyperparameters to incorporate the late-2025 "
            f"structural demand regime shift.",
            RED,
            RED_BG,
        ),
        (
            "2. HIGH — Activate Air-Bridge Playbook on Congested Lanes",
            f"Pre-authorize selective Air-Bridge shipments for high-value, lightweight SKUs on "
            f"<b>{h1['lane_id']}</b> (${float(h1['q3_2025_avg_demurrage_usd_per_feu']):,.0f}/FEU Q3 avg demurrage, "
            f"{float(h1['q3_2025_peak_dwell_days']):.1f}d peak) and <b>{h2['lane_id']}</b> "
            f"(${float(h2['q3_2025_avg_demurrage_usd_per_feu']):,.0f}/FEU). Highest historical mode-shift upside: "
            f"<b>{top_air_lane['lane_id']}</b> (${float(top_air_lane['est_arbitrage_savings_usd']):,.0f}).",
            AMBER,
            AMBER_BG,
        ),
        (
            "3. MEDIUM — Refresh Stochastic Safety Stock &amp; Free-Time Contracts",
            f"Replace static 14-day-cover rules with stochastic SS/ROP/EOQ (95% CSL releases <b>${wc_freed_usd:,.0f}</b> in working "
            f"capital portfolio-wide while hedging lead-time variance). Negotiate +3 free demurrage days on "
            f"<b>{h1['lane_id']}</b> and <b>{h2['lane_id']}</b> ahead of peak congestion quarters.",
            TEAL,
            TEAL_BG,
        ),
    ]
    story.append(Paragraph("Top 3 Prioritized Operational Actions", styles["section_h"]))
    act_rows = []
    act_style = [
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]
    for i, (title_txt, desc_txt, fg, bg) in enumerate(actions):
        t_style = ParagraphStyle(f"act_t_{i}", parent=styles["action_item"], fontName="Helvetica-Bold", textColor=fg)
        act_rows.append([Paragraph(title_txt, t_style), Paragraph(desc_txt, styles["action_item"])])
        act_style.append(("BACKGROUND", (0, i), (0, i), bg))
        act_style.append(("BACKGROUND", (1, i), (1, i), ROW_ALT if i % 2 == 1 else WHITE))
    act_tbl = Table(act_rows, colWidths=[CONTENT_W * 0.30, CONTENT_W * 0.70])
    act_tbl.setStyle(TableStyle(act_style))
    story.append(act_tbl)

    story.append(Spacer(1, 0.22 * inch))
    story.append(_page_footer(3, as_of_date, styles))

    # Build PDF
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=0.45 * inch,
        bottomMargin=0.35 * inch,
        title=f"Meridian Weekly Drift Report ({as_of_date})",
        author="Meridian Global Freight & Supply Co. Analytics Engine",
    )
    doc.build(story)


def main() -> int:
    out_path = REPORTS_DIR / "weekly_drift_report.pdf"
    _build_pdf(out_path)
    raw = out_path.read_bytes()
    print(f"Generated {out_path} ({len(raw):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
