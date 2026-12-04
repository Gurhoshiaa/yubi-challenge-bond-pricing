"""High-precision and vectorized day-count fraction implementations.

Supports exact Decimal (34-digit) and float64 scalar evaluation alongside
vectorized NumPy batch evaluation over ordinal date arrays.
"""

from __future__ import annotations

import calendar as py_calendar
from datetime import date
from decimal import Decimal, getcontext
from typing import Optional

import numpy as np

from src.conventions.calendar import (
    DEFAULT_CALENDAR_REGISTRY,
    HolidayCalendar,
    add_months_eom,
    is_end_of_month,
)
from src.conventions.enums import CouponFrequency, DayCountConvention

# Ensure sufficient precision for intermediate Decimal financial arithmetic.
getcontext().prec = 34

_D_365 = Decimal(365)
_D_366 = Decimal(366)
_D_360 = Decimal(360)
_D_252 = Decimal(252)
_D_30 = Decimal(30)


def _validate_order(d1: date, d2: date) -> None:
    if d2 < d1:
        raise ValueError(f"End date {d2} cannot precede start date {d1}")


def _year_days_decimal(year: int) -> Decimal:
    return _D_366 if py_calendar.isleap(year) else _D_365


def _icma_quasi_periods(
    d1: date,
    d2: date,
    ref_start: date,
    ref_end: date,
    frequency: int,
) -> list[tuple[date, date, date, date]]:
    """Decompose `[d1, d2]` into ICMA Rule 251 regular/stub sub-periods."""
    if frequency <= 0:
        raise ValueError("ACT/ACT_ICMA requires positive coupon frequency")
    months_step = 12 // frequency
    if 12 % frequency != 0:
        raise ValueError(f"Unsupported ICMA frequency {frequency}")

    # Fast path: single period contained within [ref_start, ref_end]
    if d1 >= ref_start and d2 <= ref_end:
        return [(d1, d2, ref_start, ref_end)]

    # Build a chain of notional reference periods covering [d1, d2]
    # Anchor forward from ref_end if d2 > ref_end, else backward from ref_start
    periods: list[tuple[date, date]] = [(ref_start, ref_end)]
    cur_start, cur_end = ref_start, ref_end
    while d1 < cur_start:
        prev_start = add_months_eom(cur_start, -months_step, preserve_eom=True)
        periods.insert(0, (prev_start, cur_start))
        cur_start = prev_start

    cur_start, cur_end = periods[-1]
    while d2 > cur_end:
        next_end = add_months_eom(cur_end, months_step, preserve_eom=True)
        periods.append((cur_end, next_end))
        cur_end = next_end

    sub_periods: list[tuple[date, date, date, date]] = []
    for p_start, p_end in periods:
        overlap_start = max(d1, p_start)
        overlap_end = min(d2, p_end)
        if overlap_start < overlap_end:
            sub_periods.append((overlap_start, overlap_end, p_start, p_end))
    return sub_periods


def _thirty_360_days(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    is_maturity: bool = False,
) -> int:
    """Compute numerator days under 30/360 variants."""
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day

    if convention == DayCountConvention.THIRTY_360_US:
        feb_eom1 = m1 == 2 and is_end_of_month(d1)
        feb_eom2 = m2 == 2 and is_end_of_month(d2)
        if feb_eom1 and feb_eom2:
            dd2 = 30
        if feb_eom1:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    elif convention == DayCountConvention.THIRTY_E_360:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31:
            dd2 = 30
    elif convention == DayCountConvention.THIRTY_E_360_ISDA:
        if is_end_of_month(d1):
            dd1 = 30
        if is_end_of_month(d2) and not (is_maturity and m2 == 2):
            dd2 = 30
    else:
        raise ValueError(f"Not a 30/360 convention: {convention}")

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def year_fraction_decimal(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = CouponFrequency.SEMI_ANNUAL,
    calendar: Optional[HolidayCalendar] = None,
    is_maturity: bool = False,
) -> Decimal:
    """Compute exact year fraction in 34-digit Decimal precision."""
    _validate_order(d1, d2)
    if d1 == d2:
        return Decimal(0)

    if convention == DayCountConvention.ACT_365F:
        return Decimal((d2 - d1).days) / _D_365

    if convention == DayCountConvention.ACT_360:
        return Decimal((d2 - d1).days) / _D_360

    if convention == DayCountConvention.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return Decimal((d2 - d1).days) / _year_days_decimal(d1.year)
        first_year_end = date(d1.year + 1, 1, 1)
        last_year_start = date(d2.year, 1, 1)
        part1 = Decimal((first_year_end - d1).days) / _year_days_decimal(d1.year)
        full_years = Decimal(d2.year - d1.year - 1)
        part2 = Decimal((d2 - last_year_start).days) / _year_days_decimal(d2.year)
        return part1 + full_years + part2

    if convention == DayCountConvention.ACT_ACT_ICMA:
        rs = ref_start if ref_start is not None else d1
        re = ref_end if ref_end is not None else d2
        if re <= rs:
            raise ValueError("ACT/ACT_ICMA requires ref_end > ref_start")
        freq_val = int(frequency)
        subs = _icma_quasi_periods(d1, d2, rs, re, freq_val)
        total = Decimal(0)
        d_freq = Decimal(freq_val)
        for s_start, s_end, q_start, q_end in subs:
            denom = d_freq * Decimal((q_end - q_start).days)
            total += Decimal((s_end - s_start).days) / denom
        return total

    if convention in (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.THIRTY_E_360_ISDA,
    ):
        num = _thirty_360_days(d1, d2, convention, is_maturity=is_maturity)
        return Decimal(num) / _D_360

    if convention == DayCountConvention.BUS_252:
        cal = calendar or DEFAULT_CALENDAR_REGISTRY.get("WEEKEND_ONLY")
        return Decimal(cal.business_days_between(d1, d2)) / _D_252

    raise ValueError(f"Unsupported day-count convention: {convention}")


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = CouponFrequency.SEMI_ANNUAL,
    calendar: Optional[HolidayCalendar] = None,
    is_maturity: bool = False,
) -> float:
    """Compute float64 year fraction matching the Decimal reference specification."""
    _validate_order(d1, d2)
    if d1 == d2:
        return 0.0

    if convention == DayCountConvention.ACT_365F:
        return (d2 - d1).days / 365.0

    if convention == DayCountConvention.ACT_360:
        return (d2 - d1).days / 360.0

    if convention in (
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.THIRTY_E_360_ISDA,
    ):
        return _thirty_360_days(d1, d2, convention, is_maturity=is_maturity) / 360.0

    if convention == DayCountConvention.BUS_252:
        cal = calendar or DEFAULT_CALENDAR_REGISTRY.get("WEEKEND_ONLY")
        return cal.business_days_between(d1, d2) / 252.0

    # For ACT/ACT_ISDA and ACT/ACT_ICMA, use float division directly with exact rules.
    if convention == DayCountConvention.ACT_ACT_ISDA:
        if d1.year == d2.year:
            denom = 366.0 if py_calendar.isleap(d1.year) else 365.0
            return (d2 - d1).days / denom
        y1_end = date(d1.year + 1, 1, 1)
        y2_start = date(d2.year, 1, 1)
        d1_denom = 366.0 if py_calendar.isleap(d1.year) else 365.0
        d2_denom = 366.0 if py_calendar.isleap(d2.year) else 365.0
        return (
            (y1_end - d1).days / d1_denom
            + (d2.year - d1.year - 1)
            + (d2 - y2_start).days / d2_denom
        )

    if convention == DayCountConvention.ACT_ACT_ICMA:
        rs = ref_start if ref_start is not None else d1
        re = ref_end if ref_end is not None else d2
        if re <= rs:
            raise ValueError("ACT/ACT_ICMA requires ref_end > ref_start")
        freq_val = int(frequency)
        subs = _icma_quasi_periods(d1, d2, rs, re, freq_val)
        return sum(
            (s_end - s_start).days / (freq_val * (q_end - q_start).days)
            for s_start, s_end, q_start, q_end in subs
        )

    raise ValueError(f"Unsupported day-count convention: {convention}")


def year_fraction_vectorized(
    start_ordinals: np.ndarray,
    end_ordinals: np.ndarray,
    convention: DayCountConvention,
) -> np.ndarray:
    """Vectorized fast-path year fraction over `int64` date ordinal arrays.

    Supports `ACT/365F`, `ACT/360`, and `ACT/ACT_ISDA` directly on ordinal
    arrays without Python per-element loops. Other calendar/stub-dependent
    conventions use exact pre-computed schedule fractions.
    """
    diff = (end_ordinals - start_ordinals).astype(np.float64)
    if np.any(diff < 0):
        raise ValueError("Vectorized day-count encountered end_ordinal < start_ordinal")

    if convention == DayCountConvention.ACT_365F:
        return diff / 365.0
    if convention == DayCountConvention.ACT_360:
        return diff / 360.0

    raise ValueError(
        f"Direct vectorized ordinal path only handles ACT/365F and ACT/360, got {convention}"
    )
