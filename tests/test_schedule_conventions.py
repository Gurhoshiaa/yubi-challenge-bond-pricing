"""Tests for complex term-sheet schedule generation and accrued interest edge cases."""

from datetime import date

import pytest

from src.conventions.calendar import DEFAULT_CALENDAR_REGISTRY
from src.conventions.enums import BondStructure, CouponFrequency, DayCountConvention, StubConvention
from src.instruments.schedule import generate_schedule
from src.instruments.term_sheet import AmortizationStep, BondTermSheet, StepCoupon


def test_short_and_long_first_stub_generation() -> None:
    base_kwargs = dict(
        issue_date=date(2025, 4, 10),
        maturity_date=date(2027, 6, 30),
        coupon_rate=0.08,
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    short_ts = BondTermSheet(
        instrument_id="SHORT_FIRST_TEST", stub_convention=StubConvention.SHORT_FIRST, **base_kwargs
    )
    long_ts = BondTermSheet(
        instrument_id="LONG_FIRST_TEST", stub_convention=StubConvention.LONG_FIRST, **base_kwargs
    )
    s_short = generate_schedule(short_ts)
    s_long = generate_schedule(long_ts)

    assert len(s_short.periods) == 5
    assert s_short.periods[0].accrual_start == date(2025, 4, 10)
    assert s_short.periods[0].accrual_end == date(2025, 6, 30)
    assert s_short.periods[0].is_stub is True

    assert len(s_long.periods) == 4
    assert s_long.periods[0].accrual_start == date(2025, 4, 10)
    assert s_long.periods[0].accrual_end == date(2025, 12, 31)
    assert s_long.periods[0].is_stub is True


def test_ex_dividend_negative_accrued_boundary() -> None:
    cal = DEFAULT_CALENDAR_REGISTRY.get("WEEKEND_ONLY")
    ts = BondTermSheet(
        instrument_id="EX_DIV_TEST",
        issue_date=date(2025, 6, 20),
        maturity_date=date(2030, 6, 20),
        coupon_rate=0.072,
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        calendar="WEEKEND_ONLY",
        ex_div_days=5,
        ex_div_business_days=True,
    )
    sched = generate_schedule(ts, calendar=cal)
    # Period 2 ends Saturday 2026-06-20 -> payment rolls to Mon 2026-06-22
    p2 = sched.periods[1]
    assert p2.ex_div_date is not None

    # Day before ex_div_date has positive accrued interest; on ex_div_date has negative accrued
    day_before = date.fromordinal(p2.ex_div_date.toordinal() - 1)
    acc_before = sched.accrued_interest(day_before, ts, calendar=cal)
    acc_on = sched.accrued_interest(p2.ex_div_date, ts, calendar=cal)
    assert acc_before > 0.0
    assert acc_on < 0.0


def test_amortizing_principal_conservation_and_coupon_step_down() -> None:
    ts = BondTermSheet(
        instrument_id="AMORT_TEST",
        structure=BondStructure.AMORTIZING,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        face_value=1000.0,
        coupon_rate=0.10,
        frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        amortization_schedule=(
            AmortizationStep(payment_date=date(2026, 1, 1), principal_pct=0.40),
            AmortizationStep(payment_date=date(2027, 1, 1), principal_pct=0.60),
        ),
    )
    sched = generate_schedule(ts)
    assert len(sched.periods) == 2
    assert abs(sum(p.principal_payment for p in sched.periods) - 1000.0) < 1e-9
    assert abs(sched.periods[0].notional_start - 1000.0) < 1e-9
    assert abs(sched.periods[1].notional_start - 600.0) < 1e-9
    assert sched.periods[1].coupon_payment < sched.periods[0].coupon_payment


def test_step_up_and_frn_cap_floor() -> None:
    step_ts = BondTermSheet(
        instrument_id="STEP_TEST",
        structure=BondStructure.STEP_UP,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_rate=0.06,
        frequency=CouponFrequency.ANNUAL,
        step_coupons=(
            StepCoupon(effective_date=date(2026, 1, 1), coupon_rate=0.08),
            StepCoupon(effective_date=date(2027, 1, 1), coupon_rate=0.10),
        ),
    )
    step_sched = generate_schedule(step_ts)
    assert [p.coupon_rate for p in step_sched.periods] == [0.06, 0.08, 0.10]

    frn_ts = BondTermSheet(
        instrument_id="FRN_TEST",
        structure=BondStructure.FLOATING_RATE,
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        frequency=CouponFrequency.ANNUAL,
        spread_bps=100.0,
        floor_rate=0.05,
        cap_rate=0.09,
    )
    # Forward rates [0.02 -> clamped to 0.05 floor, 0.06 -> 0.07, 0.12 -> clamped to 0.09 cap]
    frn_sched = generate_schedule(frn_ts, forward_rates=[0.02, 0.06, 0.12])
    assert abs(frn_sched.periods[0].coupon_rate - 0.05) < 1e-12
    assert abs(frn_sched.periods[1].coupon_rate - 0.07) < 1e-12
    assert abs(frn_sched.periods[2].coupon_rate - 0.09) < 1e-12
