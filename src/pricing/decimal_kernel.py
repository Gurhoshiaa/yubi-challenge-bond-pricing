"""34-digit Decimal reference pricing kernel for numerical parity verification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, getcontext
from typing import Optional

from src.conventions.calendar import HolidayCalendar
from src.conventions.daycount import year_fraction_decimal
from src.conventions.enums import BondStructure, CouponFrequency, DayCountConvention
from src.instruments.schedule import CashFlowSchedule
from src.instruments.term_sheet import BondTermSheet

getcontext().prec = 34


@dataclass(frozen=True, slots=True)
class DecimalValuationResult:
    """Exact Decimal pricing and risk metrics (per 100 face and notional)."""

    instrument_id: str
    dirty_price_pct: Decimal
    clean_price_pct: Decimal
    accrued_interest_pct: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    dv01_per_100: Decimal
    convexity: Decimal


def build_decimal_period_weights(
    term_sheet: BondTermSheet,
    schedule: CashFlowSchedule,
    settlement_date: date,
    calendar: Optional[HolidayCalendar] = None,
) -> tuple[list[Decimal], list[Decimal], int]:
    """Compute future `(cash_flows_dec, period_weights_dec, comp_freq)` as of `settlement_date`.

    Returns cash flows normalized per 100 face value, and compounding period
    exponents `w_j` under the bond's compounding frequency `m`.
    """
    freq = int(term_sheet.frequency)
    comp_freq = freq if freq > 0 else int(CouponFrequency.SEMI_ANNUAL)
    m_dec = Decimal(comp_freq)
    scale = Decimal(100) / Decimal(str(term_sheet.face_value))

    if (
        term_sheet.structure == BondStructure.ZERO_COUPON
        or term_sheet.frequency == CouponFrequency.ZERO
    ):
        last_p = schedule.periods[-1]
        if last_p.payment_date <= settlement_date:
            return [], [], comp_freq
        t_mat = year_fraction_decimal(
            settlement_date,
            last_p.payment_date,
            term_sheet.day_count,
            calendar=calendar,
            is_maturity=True,
        )
        return [Decimal(str(last_p.total_cash_flow)) * scale], [t_mat * m_dec], comp_freq

    active_period = schedule.find_accrual_period(settlement_date)
    cfs: list[Decimal] = []
    weights: list[Decimal] = []
    cum_w = Decimal(0)

    for p in schedule.periods:
        if p.payment_date <= settlement_date:
            continue

        # Handle ex-dividend exclusion for the active period coupon
        is_current_ex = (
            active_period is not None
            and p.period_index == active_period.period_index
            and schedule.is_ex_dividend(settlement_date, p)
        )
        cf_val = p.principal_payment if is_current_ex else p.total_cash_flow
        cf_pct = Decimal(str(cf_val)) * scale

        if p.accrual_start <= settlement_date < p.accrual_end:
            rem_dcf = year_fraction_decimal(
                settlement_date,
                p.accrual_end,
                term_sheet.day_count,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=comp_freq,
                calendar=calendar,
                is_maturity=(p.accrual_end == term_sheet.maturity_date),
            )
            step_w = rem_dcf * m_dec
        elif settlement_date < p.accrual_start:
            step_w = p.day_count_fraction_dec * m_dec
        else:
            # Settlement after accrual_end but before delayed payment_date
            lag_dcf = year_fraction_decimal(
                settlement_date,
                p.payment_date,
                term_sheet.day_count,
                calendar=calendar,
            )
            step_w = lag_dcf * m_dec

        cum_w += step_w
        if cf_pct != Decimal(0):
            cfs.append(cf_pct)
            weights.append(cum_w)

    return cfs, weights, comp_freq


def dirty_price_from_yield_decimal(
    cfs: list[Decimal],
    weights: list[Decimal],
    comp_freq: int,
    ytm: Decimal,
) -> Decimal:
    """Exact Decimal dirty price per 100 face from annualized yield `ytm`."""
    if not cfs:
        return Decimal(0)
    base = Decimal(1) + (ytm / Decimal(comp_freq))
    if base <= Decimal(0):
        raise ValueError(f"Yield {ytm} implies non-positive compounding factor {base}")
    total = Decimal(0)
    for cf, w in zip(cfs, weights):
        # Decimal.__pow__ supports arbitrary real exponents with full precision
        total += cf * (base ** (-w))
    return total


def price_from_yield_decimal(
    term_sheet: BondTermSheet,
    schedule: CashFlowSchedule,
    settlement_date: date,
    ytm: Decimal,
    calendar: Optional[HolidayCalendar] = None,
) -> DecimalValuationResult:
    """Compute exact Decimal price and risk analytics from yield `ytm`."""
    cfs, weights, comp_freq = build_decimal_period_weights(
        term_sheet, schedule, settlement_date, calendar=calendar
    )
    accrued_raw = schedule.accrued_interest(
        settlement_date, term_sheet, calendar=calendar, use_decimal=True
    )
    assert isinstance(accrued_raw, Decimal)
    accrued_pct = accrued_raw * (Decimal(100) / Decimal(str(term_sheet.face_value)))
    dirty = dirty_price_from_yield_decimal(cfs, weights, comp_freq, ytm)
    clean = dirty - accrued_pct
    mac_dur, mod_dur, dv01, conv = risk_metrics_from_yield_decimal(
        cfs, weights, comp_freq, ytm, dirty
    )
    return DecimalValuationResult(
        instrument_id=term_sheet.instrument_id,
        dirty_price_pct=dirty,
        clean_price_pct=clean,
        accrued_interest_pct=accrued_pct,
        ytm=ytm,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        dv01_per_100=dv01,
        convexity=conv,
    )


def risk_metrics_from_yield_decimal(
    cfs: list[Decimal],
    weights: list[Decimal],
    comp_freq: int,
    ytm: Decimal,
    dirty_price: Optional[Decimal] = None,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Return `(macaulay_duration, modified_duration, dv01_per_100, convexity)`."""
    dirty = (
        dirty_price
        if dirty_price is not None
        else dirty_price_from_yield_decimal(cfs, weights, comp_freq, ytm)
    )
    if dirty <= Decimal(0) or not cfs:
        z = Decimal(0)
        return z, z, z, z

    m = Decimal(comp_freq)
    base = Decimal(1) + ytm / m
    weighted_t = Decimal(0)
    second_deriv_sum = Decimal(0)

    for cf, w in zip(cfs, weights):
        pv = cf * (base ** (-w))
        t_years = w / m
        weighted_t += t_years * pv
        second_deriv_sum += pv * w * (w + Decimal(1))

    mac_dur = weighted_t / dirty
    mod_dur = mac_dur / base
    dv01 = mod_dur * dirty * Decimal("0.0001")
    convexity = second_deriv_sum / (dirty * m * m * base * base)
    return mac_dur, mod_dur, dv01, convexity


def solve_ytm_decimal(
    cfs: list[Decimal],
    weights: list[Decimal],
    comp_freq: int,
    target_dirty_price: Decimal,
    tol: Decimal = Decimal("1e-18"),
    max_iter: int = 80,
) -> Decimal:
    """Solve YTM in 34-digit Decimal using bracketed bisection + Newton-Raphson."""
    if not cfs or target_dirty_price <= Decimal(0):
        return Decimal(0)

    m = Decimal(comp_freq)
    lo = Decimal("-0.85") * m
    if lo <= -m:
        lo = Decimal("-0.90") * m
    hi = Decimal("4.00")

    f_lo = dirty_price_from_yield_decimal(cfs, weights, comp_freq, lo) - target_dirty_price
    f_hi = dirty_price_from_yield_decimal(cfs, weights, comp_freq, hi) - target_dirty_price
    while f_hi > Decimal(0) and hi < Decimal("50.0"):
        hi *= Decimal(2)
        f_hi = dirty_price_from_yield_decimal(cfs, weights, comp_freq, hi) - target_dirty_price

    if f_lo < Decimal(0):
        raise ValueError("Target dirty price exceeds maximum possible price at lower yield bound")

    y = Decimal("0.07")
    if not (lo < y < hi):
        y = (lo + hi) / Decimal(2)

    for _ in range(max_iter):
        base = Decimal(1) + y / m
        p_val = Decimal(0)
        dp_dy = Decimal(0)
        for cf, w in zip(cfs, weights):
            pv = cf * (base ** (-w))
            p_val += pv
            dp_dy -= (w / m) * pv / base

        err = p_val - target_dirty_price
        if abs(err) <= tol:
            return y

        if err > Decimal(0):
            lo = y
        else:
            hi = y

        if dp_dy != Decimal(0):
            cand = y - err / dp_dy
            if lo < cand < hi:
                y = cand
                continue
        y = (lo + hi) / Decimal(2)

    return y
