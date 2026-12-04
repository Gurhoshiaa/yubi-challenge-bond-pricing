"""Price elasticity of demand, book-building curves, and clearing-price solver.

Supports parametric (isoelastic, logistic book-building) and non-parametric
empirical limit-order schedules coupled directly to bond cash-flow yield math.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import brentq

from src.conventions.calendar import HolidayCalendar
from src.instruments.schedule import CashFlowSchedule
from src.instruments.term_sheet import BondTermSheet
from src.pricing.vector_kernel import VectorPricingKernel, pack_batch_inputs


class DemandCurveType(str, Enum):
    ISOELASTIC = "ISOELASTIC"
    LOGISTIC_BOOK = "LOGISTIC_BOOK"
    ORDER_BOOK = "ORDER_BOOK"


class DemandOrderLevel(BaseModel):
    """Single limit-order bid level in an institutional book or auction."""

    model_config = ConfigDict(frozen=True)

    limit_clean_price_pct: float = Field(gt=0.0)
    quantity: float = Field(gt=0.0)


class DemandScheduleSpec(BaseModel):
    """Specification of bond demand elasticity or empirical order-book levels."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str
    curve_type: DemandCurveType
    target_quantity: float = Field(gt=0.0)
    reference_price_pct: float = Field(default=100.0, gt=0.0)
    reference_quantity: float = Field(default=100.0, gt=0.0)
    price_elasticity: float = Field(default=-2.5, lt=0.0)
    max_quantity: float = Field(default=500.0, gt=0.0)
    logistic_steepness: float = Field(default=15.0, gt=0.0)
    orders: tuple[DemandOrderLevel, ...] = ()

    @model_validator(mode="after")
    def _validate_spec(self) -> "DemandScheduleSpec":
        if self.curve_type == DemandCurveType.ORDER_BOOK and len(self.orders) < 2:
            raise ValueError(
                f"{self.instrument_id}: ORDER_BOOK demand requires at least 2 order levels"
            )
        return self


@dataclass(frozen=True, slots=True)
class DemandElasticityResult:
    """Comprehensive demand elasticity, clearing price, and yield-impact output."""

    instrument_id: str
    curve_type: str
    fair_clean_price_pct: float
    fair_ytm: float
    demand_at_fair_price: float
    bid_to_cover_ratio: float
    target_quantity: float
    clearing_clean_price_pct: float
    clearing_ytm: Optional[float]
    price_impact_pct: float
    yield_concession_bps: Optional[float]
    point_price_elasticity: float
    arc_elasticity_100bp: float
    yield_semi_elasticity: float
    proceeds_elasticity: float
    regime: str


def _aggregate_order_book(
    orders: tuple[DemandOrderLevel, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly increasing price nodes and monotonically decreasing cumulative qty."""
    merged: dict[float, float] = {}
    for o in orders:
        merged[o.limit_clean_price_pct] = merged.get(o.limit_clean_price_pct, 0.0) + o.quantity
    prices = np.asarray(sorted(merged.keys()), dtype=np.float64)
    qtys_at_p = np.asarray([merged[p] for p in prices], dtype=np.float64)
    # Cumulative demand at price p = sum of bids with limit_price >= p
    cum_desc = np.cumsum(qtys_at_p[::-1])[::-1]
    return prices, cum_desc


def evaluate_demand_quantity(spec: DemandScheduleSpec, clean_price_pct: float) -> float:
    """Evaluate deterministic investor demand `Q(P)` at `clean_price_pct`."""
    p = max(clean_price_pct, 1e-6)
    if spec.curve_type == DemandCurveType.ISOELASTIC:
        return spec.reference_quantity * math.pow(
            p / spec.reference_price_pct, spec.price_elasticity
        )

    if spec.curve_type == DemandCurveType.LOGISTIC_BOOK:
        exponent = spec.logistic_steepness * (p - spec.reference_price_pct) / spec.reference_price_pct
        exponent = max(-60.0, min(60.0, exponent))
        return spec.max_quantity / (1.0 + math.exp(exponent))

    # Piecewise-linear interpolation of cumulative order book (monotonically non-increasing)
    prices, cum_q = _aggregate_order_book(spec.orders)
    if p <= prices[0]:
        return float(cum_q[0])
    if p > prices[-1]:
        return 0.0
    return float(np.interp(p, prices, cum_q))


def point_price_elasticity(
    spec: DemandScheduleSpec,
    clean_price_pct: float,
    rel_step: float = 1e-4,
) -> float:
    """Compute exact or central-difference point price elasticity `(dQ/Q)/(dP/P)`."""
    p = max(clean_price_pct, 1e-6)
    if spec.curve_type == DemandCurveType.ISOELASTIC:
        return spec.price_elasticity

    if spec.curve_type == DemandCurveType.LOGISTIC_BOOK:
        q = evaluate_demand_quantity(spec, p)
        sat = q / spec.max_quantity
        return -(spec.logistic_steepness * p / spec.reference_price_pct) * (1.0 - sat)

    dp = max(p * rel_step, 1e-5)
    q_up = evaluate_demand_quantity(spec, p + dp)
    q_dn = evaluate_demand_quantity(spec, max(p - dp, 1e-6))
    q_mid = evaluate_demand_quantity(spec, p)
    if q_mid <= 1e-12:
        return 0.0
    return ((q_up - q_dn) / (2.0 * dp)) * (p / q_mid)


def arc_elasticity(
    p1: float,
    q1: float,
    p2: float,
    q2: float,
) -> float:
    """Compute midpoint arc elasticity between `(p1, q1)` and `(p2, q2)`."""
    if p1 <= 0.0 or p2 <= 0.0 or p1 == p2:
        return 0.0
    q_avg = 0.5 * (q1 + q2)
    p_avg = 0.5 * (p1 + p2)
    if q_avg <= 1e-12 or p_avg <= 1e-12:
        return 0.0
    return ((q2 - q1) / q_avg) / ((p2 - p1) / p_avg)


def solve_clearing_price(
    spec: DemandScheduleSpec,
    min_price_pct: float = 1.0,
    max_price_pct: float = 300.0,
) -> float:
    """Solve deterministically for market-clearing clean price `P*` where `Q(P*) == target`."""
    q_target = spec.target_quantity

    if spec.curve_type == DemandCurveType.ISOELASTIC:
        ratio = q_target / spec.reference_quantity
        p_star = spec.reference_price_pct * math.pow(ratio, 1.0 / spec.price_elasticity)
        return float(min(max_price_pct, max(min_price_pct, p_star)))

    if spec.curve_type == DemandCurveType.LOGISTIC_BOOK:
        if q_target >= spec.max_quantity:
            return min_price_pct
        odds = (spec.max_quantity / q_target) - 1.0
        if odds <= 0.0:
            return min_price_pct
        p_star = spec.reference_price_pct * (
            1.0 + math.log(odds) / spec.logistic_steepness
        )
        return float(min(max_price_pct, max(min_price_pct, p_star)))

    # ORDER_BOOK piecewise-linear clearing
    prices, cum_q = _aggregate_order_book(spec.orders)
    if q_target >= cum_q[0]:
        return float(prices[0])
    if q_target <= 0.0:
        return float(prices[-1])

    def obj(p_val: float) -> float:
        return evaluate_demand_quantity(spec, p_val) - q_target

    lo = float(prices[0])
    hi = float(prices[-1]) + 1e-4
    if obj(lo) * obj(hi) > 0:
        return lo if abs(obj(lo)) <= abs(obj(hi)) else hi
    return float(brentq(obj, lo, hi, xtol=1e-10, maxiter=100))


def analyze_demand_elasticity(
    spec: DemandScheduleSpec,
    fair_clean_price_pct: float,
    fair_ytm: float,
    modified_duration: float,
    term_sheet: Optional[BondTermSheet] = None,
    schedule: Optional[CashFlowSchedule] = None,
    settlement_date=None,
    calendar: Optional[HolidayCalendar] = None,
) -> DemandElasticityResult:
    """Couple bond fair valuation with demand curve to compute clearing & elasticity."""
    q_fair = evaluate_demand_quantity(spec, fair_clean_price_pct)
    bid_to_cover = q_fair / spec.target_quantity
    p_clear = solve_clearing_price(spec)
    price_impact = p_clear - fair_clean_price_pct

    eps_point = point_price_elasticity(spec, p_clear)
    dp_arc = max(fair_clean_price_pct * 0.01, 0.5)  # +/- 1% price band
    p_lo = max(fair_clean_price_pct - dp_arc, 1.0)
    p_hi = fair_clean_price_pct + dp_arc
    eps_arc = arc_elasticity(
        p_lo,
        evaluate_demand_quantity(spec, p_lo),
        p_hi,
        evaluate_demand_quantity(spec, p_hi),
    )

    # Yield semi-elasticity: d(ln Q)/dy ≈ -eps_P * D_mod
    yield_semi_elas = -eps_point * modified_duration
    proceeds_elas = 1.0 + eps_point

    clearing_ytm: Optional[float] = None
    yield_concession_bps: Optional[float] = None
    if term_sheet is not None and schedule is not None and settlement_date is not None:
        batch = pack_batch_inputs(
            [(term_sheet, schedule, calendar)],
            [settlement_date],
            settlement_date,
        )
        dirty_clear = p_clear + float(batch.accrued_pct[0])
        if dirty_clear > 0.0:
            ytm_arr, _ = VectorPricingKernel.solve_ytm_halley(
                batch.cf_matrix,
                batch.weights_matrix,
                batch.valid_mask,
                batch.comp_freq,
                np.asarray([dirty_clear], dtype=np.float64),
                initial_ytm=np.asarray([fair_ytm], dtype=np.float64),
            )
            clearing_ytm = float(ytm_arr[0])
            yield_concession_bps = (clearing_ytm - fair_ytm) * 10_000.0
    elif modified_duration > 1e-9 and fair_clean_price_pct > 0.0:
        approx_dy = -(price_impact / fair_clean_price_pct) / modified_duration
        clearing_ytm = fair_ytm + approx_dy
        yield_concession_bps = approx_dy * 10_000.0

    abs_e = abs(eps_point)
    if abs_e < 0.99:
        regime = "INELASTIC"
    elif abs_e <= 1.01:
        regime = "UNIT_ELASTIC"
    else:
        regime = "ELASTIC"

    return DemandElasticityResult(
        instrument_id=spec.instrument_id,
        curve_type=spec.curve_type.value,
        fair_clean_price_pct=fair_clean_price_pct,
        fair_ytm=fair_ytm,
        demand_at_fair_price=q_fair,
        bid_to_cover_ratio=bid_to_cover,
        target_quantity=spec.target_quantity,
        clearing_clean_price_pct=p_clear,
        clearing_ytm=clearing_ytm,
        price_impact_pct=price_impact,
        yield_concession_bps=yield_concession_bps,
        point_price_elasticity=eps_point,
        arc_elasticity_100bp=eps_arc,
        yield_semi_elasticity=yield_semi_elas,
        proceeds_elasticity=proceeds_elas,
        regime=regime,
    )
