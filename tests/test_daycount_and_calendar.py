"""Unit and property tests for calendars, rolling rules, and day-count fractions."""

from datetime import date, timedelta
from decimal import Decimal
import random

import numpy as np
import pytest

from src.conventions.calendar import DEFAULT_CALENDAR_REGISTRY, HolidayCalendar, add_months_eom
from src.conventions.daycount import (
    year_fraction,
    year_fraction_decimal,
    year_fraction_vectorized,
)
from src.conventions.enums import BusinessDayConvention, CouponFrequency, DayCountConvention


def test_modified_following_reverses_at_month_end() -> None:
    cal = DEFAULT_CALENDAR_REGISTRY.get("WEEKEND_ONLY")
    # 2026-10-31 is Saturday -> Following would be Nov 2 (next month),
    # so Modified Following must roll back to Friday 2026-10-30.
    d = date(2026, 10, 31)
    assert cal.adjust(d, BusinessDayConvention.FOLLOWING) == date(2026, 11, 2)
    assert cal.adjust(d, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 10, 30)


def test_modified_preceding_reverses_at_month_start() -> None:
    cal = DEFAULT_CALENDAR_REGISTRY.get("WEEKEND_ONLY")
    # 2026-11-01 is Sunday -> Preceding would be Oct 30 (prev month),
    # so Modified Preceding must roll forward to Monday 2026-11-02.
    d = date(2026, 11, 1)
    assert cal.adjust(d, BusinessDayConvention.PRECEDING) == date(2026, 10, 30)
    assert cal.adjust(d, BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 11, 2)


def test_business_days_between_matches_naive_counter() -> None:
    cal = HolidayCalendar(
        "TEST_CAL",
        holidays=[date(2026, 1, 26), date(2026, 5, 1), date(2026, 8, 15), date(2026, 10, 2)],
    )
    rng = random.Random(12345)
    base = date(2025, 12, 1)
    for _ in range(100):
        a = base + timedelta(days=rng.randint(0, 365))
        b = a + timedelta(days=rng.randint(0, 400))
        expected = sum(
            1
            for k in range((b - a).days)
            if cal.is_business_day(a + timedelta(days=k))
        )
        assert cal.business_days_between(a, b) == expected


def test_add_months_eom_preservation() -> None:
    assert add_months_eom(date(2024, 2, 29), 12, preserve_eom=True) == date(2025, 2, 28)
    assert add_months_eom(date(2025, 2, 28), 12, preserve_eom=True) == date(2026, 2, 28)
    assert add_months_eom(date(2025, 2, 28), 1, preserve_eom=True) == date(2025, 3, 31)
    assert add_months_eom(date(2025, 2, 28), 1, preserve_eom=False) == date(2025, 3, 28)


def test_act_act_isda_leap_and_non_leap_additivity() -> None:
    # Full leap year 2024 -> 1.0 exactly
    assert year_fraction_decimal(
        date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA
    ) == Decimal(1)
    # Split across 2024 (leap: 366) and 2025 (non-leap: 365)
    d1, d_mid, d2 = date(2024, 7, 1), date(2025, 1, 1), date(2025, 7, 1)
    f_total = year_fraction_decimal(d1, d2, DayCountConvention.ACT_ACT_ISDA)
    f_1 = year_fraction_decimal(d1, d_mid, DayCountConvention.ACT_ACT_ISDA)
    f_2 = year_fraction_decimal(d_mid, d2, DayCountConvention.ACT_ACT_ISDA)
    assert f_total == f_1 + f_2


def test_act_act_icma_regular_and_long_stub() -> None:
    # Regular semi-annual period
    f_reg = year_fraction_decimal(
        date(2026, 1, 15),
        date(2026, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2026, 1, 15),
        ref_end=date(2026, 7, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
    )
    assert f_reg == Decimal("0.5")

    # Long first stub: 2025-11-15 -> 2026-07-15 (~8 months), quasi period 2026-01-15 -> 2026-07-15
    f_long = year_fraction_decimal(
        date(2025, 11, 15),
        date(2026, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2026, 1, 15),
        ref_end=date(2026, 7, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
    )
    assert Decimal("0.65") < f_long < Decimal("0.70")


def test_thirty_360_variants() -> None:
    # Feb EOM difference between 30/360_US and 30E/360
    d1, d2 = date(2025, 2, 28), date(2025, 3, 31)
    us = year_fraction(d1, d2, DayCountConvention.THIRTY_360_US)
    eu = year_fraction(d1, d2, DayCountConvention.THIRTY_E_360)
    # US: d1 becomes 30, d2 becomes 30 => 30 days / 360
    assert abs(us - 30.0 / 360.0) < 1e-14
    # 30E/360: d1 stays 28, d2 becomes 30 => 32 days / 360
    assert abs(eu - 32.0 / 360.0) < 1e-14


@pytest.mark.parametrize(
    "convention",
    [
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.THIRTY_E_360_ISDA,
        DayCountConvention.BUS_252,
    ],
)
def test_decimal_float_daycount_parity(convention: DayCountConvention) -> None:
    d1, d2 = date(2024, 2, 29), date(2027, 8, 31)
    dec_val = float(year_fraction_decimal(d1, d2, convention))
    flt_val = year_fraction(d1, d2, convention)
    assert abs(dec_val - flt_val) < 1e-14


def test_vectorized_daycount_matches_scalar() -> None:
    starts = np.array([date(2025, 1, 1).toordinal(), date(2026, 3, 15).toordinal()], dtype=np.int64)
    ends = np.array([date(2025, 7, 1).toordinal(), date(2028, 9, 15).toordinal()], dtype=np.int64)
    for conv in (DayCountConvention.ACT_365F, DayCountConvention.ACT_360):
        vec = year_fraction_vectorized(starts, ends, conv)
        for i in range(2):
            scalar = year_fraction(date.fromordinal(int(starts[i])), date.fromordinal(int(ends[i])), conv)
            assert abs(float(vec[i]) - scalar) < 1e-15
