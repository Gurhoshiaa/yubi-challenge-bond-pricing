"""Empirical proof of core fixed-income pricing and numerical parity invariants."""

from datetime import date, timedelta
from decimal import Decimal
import math

import numpy as np
import pytest

from src.conventions.calendar import DEFAULT_CALENDAR_REGISTRY
from src.conventions.enums import (
    BondStructure,
    BusinessDayConvention,
    CouponFrequency,
    DayCountConvention,
    StubConvention,
)
from src.instruments.schedule import generate_schedule
from src.instruments.term_sheet import BondTermSheet, EmbeddedOption
from src.market.curve import CreditSpreadCurve, YieldCurve
from src.market.snapshot import CurveNode, CurveSpec, MarketDataSnapshot
from src.pricing.decimal_kernel import (
    build_decimal_period_weights,
    price_from_yield_decimal,
    solve_ytm_decimal,
)
from src.pricing.engine import BondPricingEngine
from src.pricing.lattice import price_callable_puttable_lattice
from src.pricing.vector_kernel import VectorPricingKernel, pack_batch_inputs


def _flat_snapshot(val_date: date, rate: float = 0.075, vol_bps: float = 95.0) -> MarketDataSnapshot:
    return MarketDataSnapshot(
        snapshot_id="FLAT_TEST",
        valuation_date=val_date,
        default_curve_id="FLAT",
        short_rate_vol_bps=vol_bps,
        curves={
            "FLAT": CurveSpec(
                curve_id="FLAT",
                nodes=(
                    CurveNode(tenor_years=0.5, rate=rate),
                    CurveNode(tenor_years=5.0, rate=rate),
                    CurveNode(tenor_years=30.0, rate=rate),
                ),
            )
        },
        credit_spreads={"AAA": {1.0: 0.0, 10.0: 0.0}},
    )


@pytest.mark.parametrize(
    "frequency",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMI_ANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
def test_par_bond_exact_identity(frequency: CouponFrequency) -> None:
    """When coupon == yield on issue date with unadjusted regular periods, clean == 100."""
    issue = date(2026, 6, 15)
    ts = BondTermSheet(
        instrument_id=f"PAR_{frequency.name}",
        issue_date=issue,
        maturity_date=date(2031, 6, 15),
        coupon_rate=0.08,
        frequency=frequency,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(ts)
    dec_res = price_from_yield_decimal(ts, sched, issue, Decimal("0.08"))
    assert abs(float(dec_res.clean_price_pct) - 100.0) < 1e-12
    assert abs(float(dec_res.accrued_interest_pct)) < 1e-15


def test_zero_coupon_analytical_equivalence() -> None:
    issue = date(2026, 6, 15)
    mat = date(2031, 6, 15)
    ts = BondTermSheet(
        instrument_id="ZERO_EQ",
        structure=BondStructure.ZERO_COUPON,
        issue_date=issue,
        maturity_date=mat,
        coupon_rate=0.0,
        frequency=CouponFrequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    sched = generate_schedule(ts)
    y = 0.08
    dec_res = price_from_yield_decimal(ts, sched, issue, Decimal("0.08"))
    t_yr = (mat - issue).days / 365.0
    expected = 100.0 / ((1.0 + y / 2.0) ** (2.0 * t_yr))
    assert abs(float(dec_res.dirty_price_pct) - expected) < 1e-12
    assert abs(float(dec_res.macaulay_duration) - t_yr) < 1e-12


def test_price_yield_monotonicity_convexity_and_round_trip() -> None:
    ts = BondTermSheet(
        instrument_id="ROUNDTRIP",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2035, 1, 15),
        coupon_rate=0.0825,
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    settle = date(2026, 6, 16)
    sched = generate_schedule(ts)
    cal = DEFAULT_CALENDAR_REGISTRY.get(ts.calendar)
    batch = pack_batch_inputs([(ts, sched, cal)], [settle], settle)

    yields = np.array([-0.015, 0.02, 0.075, 0.14, 0.35], dtype=np.float64)
    prices = np.array(
        [
            VectorPricingKernel.dirty_price_from_yield(
                batch.cf_matrix,
                batch.weights_matrix,
                batch.valid_mask,
                batch.comp_freq,
                np.array([y]),
            )[0]
            for y in yields
        ]
    )
    # Strictly decreasing in yield
    assert np.all(np.diff(prices) < 0.0)
    # Positive convexity between yields[1] and yields[3]
    y_mid = 0.5 * (yields[1] + yields[3])
    p_mid = VectorPricingKernel.dirty_price_from_yield(
        batch.cf_matrix, batch.weights_matrix, batch.valid_mask, batch.comp_freq, np.array([y_mid])
    )[0]
    assert p_mid < 0.5 * (prices[1] + prices[3])

    # Round-trip YTM recovery across extreme yields
    for y, p in zip(yields, prices):
        y_solved, fb = VectorPricingKernel.solve_ytm_halley(
            batch.cf_matrix,
            batch.weights_matrix,
            batch.valid_mask,
            batch.comp_freq,
            np.array([p]),
        )
        assert fb == 0
        assert abs(float(y_solved[0]) - y) < 1e-10


def test_pull_to_par_convergence() -> None:
    """On coupon dates, premium bond pulls down to 100 and discount pulls up to 100."""
    issue = date(2025, 6, 15)
    mat = date(2030, 6, 15)
    prem_ts = BondTermSheet(
        instrument_id="PREM",
        issue_date=issue,
        maturity_date=mat,
        coupon_rate=0.10,
        frequency=CouponFrequency.ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    disc_ts = prem_ts.model_copy(update={"instrument_id": "DISC", "coupon_rate": 0.05})
    prem_sched = generate_schedule(prem_ts)
    disc_sched = generate_schedule(disc_ts)

    y = Decimal("0.075")
    coupon_dates = [date(2025 + k, 6, 15) for k in range(5)]
    prem_prices = [float(price_from_yield_decimal(prem_ts, prem_sched, d, y).clean_price_pct) for d in coupon_dates]
    disc_prices = [float(price_from_yield_decimal(disc_ts, disc_sched, d, y).clean_price_pct) for d in coupon_dates]

    assert all(p > 100.0 for p in prem_prices)
    assert np.all(np.diff(prem_prices) < 0.0)
    assert all(p < 100.0 for p in disc_prices)
    assert np.all(np.diff(disc_prices) > 0.0)


def test_callable_bullet_puttable_dominance_and_ytw_invariant() -> None:
    """P_callable <= P_bullet <= P_puttable and YTW_callable <= YTM_callable."""
    val_date = date(2026, 6, 15)
    snap = _flat_snapshot(val_date, rate=0.072, vol_bps=95.0)
    common = dict(
        issue_date=date(2025, 6, 15),
        maturity_date=date(2032, 6, 15),
        coupon_rate=0.085,
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        credit_rating="AAA",
    )
    bullet = BondTermSheet(instrument_id="BULLET", structure=BondStructure.FIXED_BULLET, **common)
    callable_b = BondTermSheet(
        instrument_id="CALLABLE",
        structure=BondStructure.CALLABLE,
        embedded_options=(
            EmbeddedOption(option_type="CALL", exercise_date=date(2028, 6, 15), strike_price=101.0),
            EmbeddedOption(option_type="CALL", exercise_date=date(2030, 6, 15), strike_price=100.0),
        ),
        **common,
    )
    puttable_b = BondTermSheet(
        instrument_id="PUTTABLE",
        structure=BondStructure.PUTTABLE,
        embedded_options=(
            EmbeddedOption(option_type="PUT", exercise_date=date(2028, 6, 15), strike_price=100.0),
        ),
        **common,
    )
    engine = BondPricingEngine(lattice_steps=64)
    summary = engine.price_portfolio([bullet, callable_b, puttable_b], snap, compute_krd=True)
    res_map = {r.instrument_id: r for r in summary.results}

    assert res_map["CALLABLE"].clean_price_pct <= res_map["BULLET"].clean_price_pct + 1e-6
    assert res_map["BULLET"].clean_price_pct <= res_map["PUTTABLE"].clean_price_pct + 1e-6
    assert res_map["CALLABLE"].ytw <= res_map["CALLABLE"].ytm + 1e-9
    assert res_map["PUTTABLE"].ytw >= res_map["PUTTABLE"].ytm - 1e-9
    # Clean + Accrued == Dirty invariant
    for r in summary.results:
        assert abs((r.clean_price_pct + r.accrued_interest_pct) - r.dirty_price_pct) < 1e-11


def test_decimal_vs_vector_parity_across_200_out_of_sample_bonds() -> None:
    """Verify exact numerical parity (< 1e-9) across 200 diverse out-of-sample bonds."""
    rng = np.random.default_rng(2026)
    val_date = date(2026, 6, 15)
    snap = _flat_snapshot(val_date, rate=0.071)
    cal = snap.get_calendar("IN_MUMBAI")
    settle = cal.add_business_days(val_date, 1)

    freqs = (CouponFrequency.ANNUAL, CouponFrequency.SEMI_ANNUAL, CouponFrequency.QUARTERLY)
    dcs = (
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    )
    stubs = (StubConvention.SHORT_FIRST, StubConvention.LONG_FIRST, StubConvention.SHORT_LAST)

    bonds: list[BondTermSheet] = []
    for i in range(200):
        is_zero = (i % 15 == 0)
        yrs = int(rng.integers(1, 20))
        issue_d = val_date - timedelta(days=int(rng.integers(20, 900)))
        mat_d = date(val_date.year + yrs, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
        bonds.append(
            BondTermSheet(
                instrument_id=f"OOS_{i:03d}",
                structure=BondStructure.ZERO_COUPON if is_zero else BondStructure.FIXED_BULLET,
                issue_date=issue_d,
                maturity_date=mat_d,
                face_value=float(rng.choice([100.0, 1000.0, 100000.0])),
                coupon_rate=0.0 if is_zero else round(float(rng.uniform(0.03, 0.14)), 4),
                frequency=CouponFrequency.ZERO if is_zero else freqs[int(rng.integers(0, len(freqs)))],
                day_count=dcs[int(rng.integers(0, len(dcs)))],
                stub_convention=stubs[int(rng.integers(0, len(stubs)))],
                ex_div_days=int(rng.choice([0, 0, 0, 5])),
            )
        )

    engine = BondPricingEngine()
    summary = engine.price_portfolio(bonds, snap, compute_krd=False, compute_z_spread=False)

    max_price_err = 0.0
    max_ytm_err = 0.0
    for ts, r in zip(bonds, summary.results):
        sched = generate_schedule(ts, calendar=cal)
        dec_res = price_from_yield_decimal(
            ts, sched, r.settlement_date, Decimal(str(r.ytm)), calendar=cal
        )
        max_price_err = max(max_price_err, abs(float(dec_res.dirty_price_pct) - r.dirty_price_pct))
        max_price_err = max(max_price_err, abs(float(dec_res.clean_price_pct) - r.clean_price_pct))

        cfs, weights, comp_f = build_decimal_period_weights(ts, sched, r.settlement_date, calendar=cal)
        dec_ytm = solve_ytm_decimal(cfs, weights, comp_f, Decimal(repr(r.dirty_price_pct)))
        max_ytm_err = max(max_ytm_err, abs(float(dec_ytm) - r.ytm))

    assert max_price_err < 1e-9
    assert max_ytm_err < 1e-10
