"""Deterministic cash-flow schedule generator supporting stubs, EOM, step-up,
amortization, ex-dividend windows, and floating-rate resets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from typing import Optional

from src.conventions.calendar import (
    DEFAULT_CALENDAR_REGISTRY,
    HolidayCalendar,
    add_months_eom,
    is_end_of_month,
)
from src.conventions.daycount import year_fraction, year_fraction_decimal
from src.conventions.enums import BondStructure, CouponFrequency, StubConvention
from src.instruments.term_sheet import BondTermSheet


@dataclass(frozen=True, slots=True)
class CashFlowPeriod:
    """Single accrual and payment period of a bond cash-flow schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    ref_start: date
    ref_end: date
    payment_date: date
    ex_div_date: Optional[date]
    day_count_fraction: float
    day_count_fraction_dec: Decimal
    coupon_rate: float
    notional_start: float
    principal_payment: float
    coupon_payment: float
    total_cash_flow: float
    is_stub: bool


@dataclass(frozen=True, slots=True)
class CashFlowSchedule:
    """Complete deterministic schedule of cash-flow periods for a bond."""

    instrument_id: str
    periods: tuple[CashFlowPeriod, ...]
    face_value: float
    redemption_factor: float

    def find_accrual_period(self, settlement_date: date) -> Optional[CashFlowPeriod]:
        """Locate the active accrual period containing `settlement_date`."""
        for p in self.periods:
            if p.accrual_start <= settlement_date < p.accrual_end:
                return p
        return None

    def is_ex_dividend(self, settlement_date: date, period: CashFlowPeriod) -> bool:
        """Return True if settlement falls inside the period's ex-dividend window."""
        return period.ex_div_date is not None and settlement_date >= period.ex_div_date

    def accrued_interest(
        self,
        settlement_date: date,
        term_sheet: BondTermSheet,
        calendar: Optional[HolidayCalendar] = None,
        use_decimal: bool = False,
    ) -> float | Decimal:
        """Compute accrued interest (per `face_value`) at `settlement_date`.

        Handles standard positive accrual, ex-dividend negative accrual, and
        amortized remaining notional.
        """
        if settlement_date <= term_sheet.issue_date or settlement_date >= term_sheet.maturity_date:
            return Decimal(0) if use_decimal else 0.0

        period = self.find_accrual_period(settlement_date)
        if period is None:
            return Decimal(0) if use_decimal else 0.0

        if term_sheet.structure == BondStructure.ZERO_COUPON or term_sheet.frequency == CouponFrequency.ZERO:
            return Decimal(0) if use_decimal else 0.0

        cal = calendar or DEFAULT_CALENDAR_REGISTRY.get(term_sheet.calendar)
        is_ex = self.is_ex_dividend(settlement_date, period)
        is_mat = period.accrual_end == term_sheet.maturity_date

        if use_decimal:
            notional_dec = Decimal(str(period.notional_start))
            rate_dec = Decimal(str(period.coupon_rate))
            if is_ex:
                rem_frac = year_fraction_decimal(
                    settlement_date,
                    period.accrual_end,
                    term_sheet.day_count,
                    ref_start=period.ref_start,
                    ref_end=period.ref_end,
                    frequency=int(term_sheet.frequency),
                    calendar=cal,
                    is_maturity=is_mat,
                )
                return -(notional_dec * rate_dec * rem_frac)
            acc_frac = year_fraction_decimal(
                period.accrual_start,
                settlement_date,
                term_sheet.day_count,
                ref_start=period.ref_start,
                ref_end=period.ref_end,
                frequency=int(term_sheet.frequency),
                calendar=cal,
                is_maturity=False,
            )
            return notional_dec * rate_dec * acc_frac

        if is_ex:
            rem_frac = year_fraction(
                settlement_date,
                period.accrual_end,
                term_sheet.day_count,
                ref_start=period.ref_start,
                ref_end=period.ref_end,
                frequency=int(term_sheet.frequency),
                calendar=cal,
                is_maturity=is_mat,
            )
            return -(period.notional_start * period.coupon_rate * rem_frac)

        acc_frac = year_fraction(
            period.accrual_start,
            settlement_date,
            term_sheet.day_count,
            ref_start=period.ref_start,
            ref_end=period.ref_end,
            frequency=int(term_sheet.frequency),
            calendar=cal,
            is_maturity=False,
        )
        return period.notional_start * period.coupon_rate * acc_frac


def _generate_unadjusted_boundaries(
    term_sheet: BondTermSheet,
) -> list[tuple[date, date, date, date, bool]]:
    """Build `(acc_start, acc_end, ref_start, ref_end, is_stub)` tuples."""
    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date
    freq = int(term_sheet.frequency)

    if term_sheet.structure == BondStructure.ZERO_COUPON or freq == 0:
        return [(issue, maturity, issue, maturity, False)]

    months_step = 12 // freq
    preserve_eom = term_sheet.end_of_month and is_end_of_month(maturity)

    # Explicit front/back coupon boundary path
    if term_sheet.first_coupon_date is not None or term_sheet.penultimate_coupon_date is not None:
        anchor_start = term_sheet.first_coupon_date or issue
        anchor_end = term_sheet.penultimate_coupon_date or maturity
        dates: list[date] = [anchor_end]
        idx = 1
        while True:
            prev_d = add_months_eom(anchor_end, -idx * months_step, preserve_eom=preserve_eom)
            if prev_d <= anchor_start:
                break
            dates.append(prev_d)
            idx += 1
        dates.reverse()
        boundaries: list[date] = []
        if issue < anchor_start:
            boundaries.append(issue)
        if not dates or dates[0] != anchor_start:
            boundaries.append(anchor_start)
        boundaries.extend(dates)
        if boundaries[-1] != maturity:
            boundaries.append(maturity)
        return _annotate_quasi_periods(boundaries, months_step, preserve_eom, issue, maturity)

    stub = term_sheet.stub_convention
    if stub in (StubConvention.NONE, StubConvention.SHORT_FIRST, StubConvention.LONG_FIRST):
        rev_dates: list[date] = [maturity]
        step_idx = 1
        while True:
            prev_d = add_months_eom(maturity, -step_idx * months_step, preserve_eom=preserve_eom)
            if prev_d <= issue:
                break
            rev_dates.append(prev_d)
            step_idx += 1
        rev_dates.reverse()
        if rev_dates[0] == issue:
            boundaries = rev_dates
        elif stub == StubConvention.LONG_FIRST and len(rev_dates) >= 2:
            boundaries = [issue] + rev_dates[1:]
        else:
            boundaries = [issue] + rev_dates
        return _annotate_quasi_periods(boundaries, months_step, preserve_eom, issue, maturity)

    # Forward stepping for SHORT_LAST / LONG_LAST
    fwd_preserve_eom = term_sheet.end_of_month and is_end_of_month(issue)
    fwd_dates: list[date] = [issue]
    step_idx = 1
    while True:
        next_d = add_months_eom(issue, step_idx * months_step, preserve_eom=fwd_preserve_eom)
        if next_d >= maturity:
            break
        fwd_dates.append(next_d)
        step_idx += 1
    if fwd_dates[-1] == maturity:
        boundaries = fwd_dates
    elif stub == StubConvention.LONG_LAST and len(fwd_dates) >= 2:
        boundaries = fwd_dates[:-1] + [maturity]
    else:
        boundaries = fwd_dates + [maturity]
    return _annotate_quasi_periods(boundaries, months_step, fwd_preserve_eom, issue, maturity)


def _annotate_quasi_periods(
    boundaries: list[date],
    months_step: int,
    preserve_eom: bool,
    issue: date,
    maturity: date,
) -> list[tuple[date, date, date, date, bool]]:
    """Attach ICMA quasi-coupon reference dates and stub flags."""
    result: list[tuple[date, date, date, date, bool]] = []
    n = len(boundaries) - 1
    for i in range(n):
        s = boundaries[i]
        e = boundaries[i + 1]
        expected_end = add_months_eom(s, months_step, preserve_eom=preserve_eom)
        expected_start = add_months_eom(e, -months_step, preserve_eom=preserve_eom)
        is_stub = (e != expected_end) and (s != expected_start)
        if i == 0 and s == issue and is_stub:
            ref_end = e
            ref_start = add_months_eom(e, -months_step, preserve_eom=preserve_eom)
        elif i == n - 1 and e == maturity and is_stub:
            ref_start = s
            ref_end = add_months_eom(s, months_step, preserve_eom=preserve_eom)
        else:
            ref_start, ref_end = s, e
        result.append((s, e, ref_start, ref_end, is_stub))
    return result


def _resolve_coupon_rate(
    acc_start: date,
    term_sheet: BondTermSheet,
    forward_rate: Optional[float] = None,
) -> float:
    """Resolve coupon rate for a period considering step-up and floating terms."""
    if term_sheet.structure == BondStructure.ZERO_COUPON or term_sheet.frequency == CouponFrequency.ZERO:
        return 0.0

    if term_sheet.structure == BondStructure.FLOATING_RATE:
        base = forward_rate if forward_rate is not None else term_sheet.coupon_rate
        rate = term_sheet.leverage * base + (term_sheet.spread_bps / 10_000.0)
        if term_sheet.floor_rate is not None:
            rate = max(rate, term_sheet.floor_rate)
        if term_sheet.cap_rate is not None:
            rate = min(rate, term_sheet.cap_rate)
        return rate

    rate = term_sheet.coupon_rate
    if term_sheet.step_coupons:
        # Step coupons sorted deterministically by effective_date
        for step in sorted(term_sheet.step_coupons, key=lambda s: s.effective_date):
            if step.effective_date <= acc_start:
                rate = step.coupon_rate
    return rate


def generate_schedule(
    term_sheet: BondTermSheet,
    calendar: Optional[HolidayCalendar] = None,
    forward_rates: Optional[list[float]] = None,
) -> CashFlowSchedule:
    """Generate the complete deterministic cash-flow schedule for a term sheet."""
    cal = calendar or DEFAULT_CALENDAR_REGISTRY.get(term_sheet.calendar)
    raw_periods = _generate_unadjusted_boundaries(term_sheet)
    n_periods = len(raw_periods)
    freq_int = int(term_sheet.frequency)
    redemption_factor = term_sheet.redemption_price / 100.0
    face = term_sheet.face_value

    # Pre-compute principal amortization per period
    principal_payments = [0.0] * n_periods
    if term_sheet.amortization_schedule:
        remaining_pct = 1.0
        sorted_amort = sorted(term_sheet.amortization_schedule, key=lambda a: a.payment_date)
        for step in sorted_amort:
            # Map each amortization date to the earliest period whose unadjusted end >= step.payment_date
            matched_idx = n_periods - 1
            for idx, (_, acc_end, _, _, _) in enumerate(raw_periods):
                if acc_end >= step.payment_date:
                    matched_idx = idx
                    break
            amt = face * step.principal_pct
            principal_payments[matched_idx] += amt
            remaining_pct -= step.principal_pct
        if remaining_pct > 1e-12:
            principal_payments[-1] += face * remaining_pct * redemption_factor
    elif term_sheet.equal_amortization and n_periods >= term_sheet.amortization_start_period:
        amort_periods = n_periods - (term_sheet.amortization_start_period - 1)
        slice_amt = face / amort_periods
        for idx in range(term_sheet.amortization_start_period - 1, n_periods):
            if idx == n_periods - 1:
                principal_payments[idx] = slice_amt * redemption_factor
            else:
                principal_payments[idx] = slice_amt
    else:
        principal_payments[-1] = face * redemption_factor

    periods: list[CashFlowPeriod] = []
    remaining_notional = face

    for idx, (u_start, u_end, r_start, r_end, is_stub) in enumerate(raw_periods):
        if term_sheet.accrual_adjusted:
            acc_start = (
                u_start
                if idx == 0
                else cal.adjust(u_start, term_sheet.business_day_convention)
            )
            acc_end = cal.adjust(u_end, term_sheet.business_day_convention)
        else:
            acc_start, acc_end = u_start, u_end

        pay_base = cal.adjust(u_end, term_sheet.business_day_convention)
        payment_date = (
            cal.add_business_days(pay_base, term_sheet.payment_lag_days)
            if term_sheet.payment_lag_days > 0
            else pay_base
        )

        if term_sheet.ex_div_days > 0:
            ex_div_date: Optional[date] = (
                cal.add_business_days(payment_date, -term_sheet.ex_div_days)
                if term_sheet.ex_div_business_days
                else payment_date - timedelta(days=term_sheet.ex_div_days)
            )
        else:
            ex_div_date = None

        is_mat = idx == n_periods - 1
        dcf_dec = year_fraction_decimal(
            acc_start,
            acc_end,
            term_sheet.day_count,
            ref_start=r_start,
            ref_end=r_end,
            frequency=max(freq_int, 1),
            calendar=cal,
            is_maturity=is_mat,
        )
        dcf = float(dcf_dec)

        fwd = forward_rates[idx] if forward_rates and idx < len(forward_rates) else None
        cpn_rate = _resolve_coupon_rate(acc_start, term_sheet, forward_rate=fwd)
        cpn_payment = remaining_notional * cpn_rate * dcf
        prin_payment = principal_payments[idx]
        total_cf = cpn_payment + prin_payment

        periods.append(
            CashFlowPeriod(
                period_index=idx + 1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                ref_start=r_start,
                ref_end=r_end,
                payment_date=payment_date,
                ex_div_date=ex_div_date,
                day_count_fraction=dcf,
                day_count_fraction_dec=dcf_dec,
                coupon_rate=cpn_rate,
                notional_start=remaining_notional,
                principal_payment=prin_payment,
                coupon_payment=cpn_payment,
                total_cash_flow=total_cf,
                is_stub=is_stub,
            )
        )

        # Reduce remaining notional by face amortized (adjusted for redemption factor on final payment)
        if idx < n_periods - 1:
            remaining_notional = max(0.0, remaining_notional - prin_payment)
        else:
            remaining_notional = 0.0

    return CashFlowSchedule(
        instrument_id=term_sheet.instrument_id,
        periods=tuple(periods),
        face_value=face,
        redemption_factor=redemption_factor,
    )
