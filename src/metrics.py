"""Single source of truth for forecasting, inventory, freight, and drift metrics.

All modeling scripts, simulators, drift monitors, PDF reports, Pytest assertions,
and Streamlit KPI cards must import and enforce the formulas defined here.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Governance Constants
# ---------------------------------------------------------------------------
EPS_PSI: Final[float] = 1e-4
PSI_STABLE_MAX: Final[float] = 0.10
PSI_MODERATE_MAX: Final[float] = 0.25

DAYS_PER_WEEK: Final[float] = 7.0
WEEKS_PER_YEAR: Final[float] = 52.0
FEU_USABLE_CBM: Final[float] = 67.0  # Standard 40' HC usable cubic meters

WAPE_SLA_MAX: Final[float] = 0.18
ABS_BIAS_SLA_MAX: Final[float] = 0.08
KS_ALPHA: Final[float] = 0.05


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------
def _to_1d_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return arr


def _validate_pair(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    yt = _to_1d_float_array(y_true, "y_true")
    yp = _to_1d_float_array(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {yt.shape}, y_pred has shape {yp.shape}."
        )
    return yt, yp


def validate_positive_inputs(**kwargs: float) -> None:
    """Validate that named numeric parameters are finite and strictly positive."""
    for name, value in kwargs.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {value}.")


# ---------------------------------------------------------------------------
# Forecast Accuracy & Asymmetric Business Cost
# ---------------------------------------------------------------------------
def wape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Weighted Absolute Percentage Error: SUM(|y - y_hat|) / SUM(y).

    Returns ``float('nan')`` when ``SUM(y_true) == 0``.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    denom = float(np.sum(yt))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(yt - yp)) / denom)


def forecast_bias(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Normalized Forecast Bias: SUM(y_hat - y) / SUM(y).

    Positive indicates over-forecasting; negative indicates under-forecasting.
    Returns ``float('nan')`` when ``SUM(y_true) == 0``.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    denom = float(np.sum(yt))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(yp - yt) / denom)


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root Mean Squared Error: sqrt(MEAN((y - y_hat)^2))."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def asymmetric_cost_array(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    c_under: ArrayLike | float,
    c_over: ArrayLike | float,
) -> NDArray[np.float64]:
    """Element-wise asymmetric business penalty ($).

    Formula:
        MAX(0, y_true - y_pred) * c_under + MAX(0, y_pred - y_true) * c_over
    """
    yt, yp = _validate_pair(y_true, y_pred)
    cu = np.broadcast_to(np.asarray(c_under, dtype=np.float64), yt.shape)
    co = np.broadcast_to(np.asarray(c_over, dtype=np.float64), yt.shape)
    if np.any(cu < 0.0) or np.any(co < 0.0):
        raise ValueError("Asymmetric cost parameters c_under and c_over must be >= 0.")
    under = np.maximum(0.0, yt - yp)
    over = np.maximum(0.0, yp - yt)
    return under * cu + over * co


def asymmetric_cost(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    c_under: ArrayLike | float,
    c_over: ArrayLike | float,
) -> float:
    """Total Business-Weighted Asymmetric Cost ($) across all observations."""
    return float(np.sum(asymmetric_cost_array(y_true, y_pred, c_under, c_over)))


def newsvendor_critical_fractile(c_under: float, c_over: float) -> float:
    """Analytical optimal quantile alpha* = c_under / (c_under + c_over)."""
    validate_positive_inputs(c_under=c_under, c_over=c_over)
    return float(c_under / (c_under + c_over))


def cost_savings_vs_naive(
    cost_model: float, cost_naive: float
) -> tuple[float, float]:
    """Return (savings_usd, savings_pct) relative to the Seasonal Naive benchmark.

    Returns ``(cost_naive - cost_model, nan)`` when ``cost_naive == 0``.
    """
    savings_usd = float(cost_naive - cost_model)
    if cost_naive == 0.0:
        return savings_usd, float("nan")
    return savings_usd, float(savings_usd / cost_naive)


# ---------------------------------------------------------------------------
# Stochastic Inventory Optimization (Weekly Demand <-> Daily Lead Times)
# ---------------------------------------------------------------------------
def stochastic_safety_stock(
    avg_d_w: float,
    sigma_d_w: float,
    avg_lt_days: float,
    sigma_lt_days: float,
    service_level: float,
) -> float:
    """Stochastic Safety Stock incorporating both demand and lead-time variance.

    Lead time inputs in days are converted to weeks (``/ 7.0``) so units match
    weekly demand parameters:
        SS = Z * sqrt((avg_lt_w * sigma_d_w^2) + (avg_d_w^2 * sigma_lt_w^2))
    """
    if not (0.0 < service_level < 1.0):
        raise ValueError(f"service_level must be in (0, 1), got {service_level}.")
    if avg_d_w < 0.0 or sigma_d_w < 0.0 or avg_lt_days < 0.0 or sigma_lt_days < 0.0:
        raise ValueError("Demand and lead-time parameters must be non-negative.")
    z_score = float(norm.ppf(service_level))
    avg_lt_w = avg_lt_days / DAYS_PER_WEEK
    sigma_lt_w = sigma_lt_days / DAYS_PER_WEEK
    variance = (avg_lt_w * (sigma_d_w ** 2)) + ((avg_d_w ** 2) * (sigma_lt_w ** 2))
    return float(z_score * math.sqrt(variance))


def reorder_point(
    avg_d_w: float,
    avg_lt_days: float,
    safety_stock: float,
) -> tuple[float, int]:
    """Return ``(rop_exact, rop_ceil)`` where ``rop_ceil`` is the order trigger."""
    if avg_d_w < 0.0 or avg_lt_days < 0.0 or safety_stock < 0.0:
        raise ValueError("avg_d_w, avg_lt_days, and safety_stock must be non-negative.")
    avg_lt_w = avg_lt_days / DAYS_PER_WEEK
    rop_exact = float((avg_d_w * avg_lt_w) + safety_stock)
    return rop_exact, int(math.ceil(rop_exact))


def eoq(
    avg_d_w: float,
    ordering_cost_usd: float,
    weekly_holding_cost_usd: float,
) -> float:
    """Economic Order Quantity using explicit annualization (52 weeks/year)."""
    if avg_d_w < 0.0:
        raise ValueError(f"avg_d_w must be non-negative, got {avg_d_w}.")
    validate_positive_inputs(
        ordering_cost_usd=ordering_cost_usd,
        weekly_holding_cost_usd=weekly_holding_cost_usd,
    )
    annual_demand = avg_d_w * WEEKS_PER_YEAR
    annual_holding_cost = weekly_holding_cost_usd * WEEKS_PER_YEAR
    return float(math.sqrt((2.0 * annual_demand * ordering_cost_usd) / annual_holding_cost))


# ---------------------------------------------------------------------------
# Freight Demurrage & Total Landed Cost
# ---------------------------------------------------------------------------
def demurrage_per_feu(
    port_dwell_days: float,
    free_demurrage_days: float,
    daily_demurrage_usd_per_feu: float,
) -> float:
    """Container demurrage cost per FEU ($): 0 when dwell <= free days."""
    if daily_demurrage_usd_per_feu < 0.0:
        raise ValueError("daily_demurrage_usd_per_feu must be non-negative.")
    excess_days = max(0.0, port_dwell_days - free_demurrage_days)
    return float(excess_days * daily_demurrage_usd_per_feu)


def pipeline_carrying_cost_per_unit(
    effective_lead_time_days: float,
    weekly_holding_cost_usd: float,
) -> float:
    """In-transit carrying cost per unit: (effective_lt_days / 7) * weekly_holding."""
    if effective_lead_time_days < 0.0 or weekly_holding_cost_usd < 0.0:
        raise ValueError(
            "effective_lead_time_days and weekly_holding_cost_usd must be non-negative."
        )
    return float((effective_lead_time_days / DAYS_PER_WEEK) * weekly_holding_cost_usd)


def total_landed_cost_per_unit(
    unit_cost: float,
    freight_per_unit: float,
    customs_duty_pct: float,
    demurrage_per_unit: float,
    effective_lead_time_days: float,
    weekly_holding_cost_usd: float,
) -> float:
    """Total Landed Cost per unit ($)."""
    if (
        unit_cost < 0.0
        or freight_per_unit < 0.0
        or customs_duty_pct < 0.0
        or demurrage_per_unit < 0.0
    ):
        raise ValueError("Cost inputs and customs_duty_pct must be non-negative.")
    duty_usd = unit_cost * customs_duty_pct
    pipeline_usd = pipeline_carrying_cost_per_unit(
        effective_lead_time_days=effective_lead_time_days,
        weekly_holding_cost_usd=weekly_holding_cost_usd,
    )
    return float(unit_cost + freight_per_unit + duty_usd + demurrage_per_unit + pipeline_usd)


# ---------------------------------------------------------------------------
# Statistical Drift Monitoring (PSI)
# ---------------------------------------------------------------------------
def compute_psi(
    expected: ArrayLike,
    actual: ArrayLike,
    n_bins: int = 10,
    eps: float = EPS_PSI,
) -> float:
    """Population Stability Index across quantile bins derived from ``expected``.

    Uses ``eps = 1e-4`` smoothing for zero-count bins and renormalizes both
    distributions so identical samples evaluate to exactly ``0.0``.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}.")

    exp = _to_1d_float_array(expected, "expected")
    act = _to_1d_float_array(actual, "actual")
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if exp.size == 0 or act.size == 0:
        raise ValueError("expected and actual must contain finite values.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))

    if edges.size < 2:
        # Degenerate constant baseline distribution
        const_val = edges[0]
        act_match = float(np.mean(np.isclose(act, const_val, atol=1e-12)))
        exp_pct = np.array([1.0 - eps, eps], dtype=np.float64)
        act_pct = np.array([act_match, 1.0 - act_match], dtype=np.float64)
        act_pct = np.where(act_pct == 0.0, eps, act_pct)
        exp_pct = exp_pct / exp_pct.sum()
        act_pct = act_pct / act_pct.sum()
        return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    # Capture out-of-range actual observations in outer bins
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = exp_counts / exp_counts.sum()
    act_pct = act_counts / act_counts.sum()

    exp_pct = np.where(exp_pct == 0.0, eps, exp_pct)
    act_pct = np.where(act_pct == 0.0, eps, act_pct)

    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_psi(psi_value: float) -> str:
    """Classify PSI score into governance bands."""
    if not np.isfinite(psi_value) or psi_value < 0.0:
        raise ValueError(f"psi_value must be finite and >= 0, got {psi_value}.")
    if psi_value < PSI_STABLE_MAX:
        return "STABLE"
    if psi_value <= PSI_MODERATE_MAX:
        return "MODERATE"
    return "SIGNIFICANT_DRIFT"
