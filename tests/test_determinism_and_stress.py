"""Determinism, adversarial edge cases, and high-throughput stress tests."""

from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.benchmark import generate_synthetic_portfolio
from src.conventions.enums import BondStructure, CouponFrequency, DayCountConvention
from src.instruments.term_sheet import AmortizationStep, BondTermSheet
from src.io import compute_payload_sha256, load_evaluation_bundle
from src.market.snapshot import CurveNode, CurveSpec, MarketDataSnapshot
from src.pricing.engine import BondPricingEngine


def test_bit_exact_determinism_across_repeated_runs() -> None:
    bundle = load_evaluation_bundle(Path("data/sample_evaluation.json"))
    engine = BondPricingEngine()
    s1 = engine.price_portfolio(list(bundle.bonds), bundle.market_data, compute_krd=True)
    s2 = engine.price_portfolio(list(bundle.bonds), bundle.market_data, compute_krd=True)
    assert compute_payload_sha256(s1) == compute_payload_sha256(s2)


def test_adversarial_extreme_bonds() -> None:
    val_date = date(2026, 6, 15)
    snap = MarketDataSnapshot(
        snapshot_id="ADVERSARIAL",
        valuation_date=val_date,
        default_curve_id="NEG",
        curves={
            "NEG": CurveSpec(
                curve_id="NEG",
                nodes=(
                    CurveNode(tenor_years=0.1, rate=-0.0075),
                    CurveNode(tenor_years=10.0, rate=-0.0025),
                    CurveNode(tenor_years=50.0, rate=0.0150),
                ),
            )
        },
    )
    bonds = [
        # 2 days to maturity
        BondTermSheet(
            instrument_id="ULTRA_SHORT_2D",
            issue_date=date(2025, 6, 17),
            maturity_date=date(2026, 6, 17),
            coupon_rate=0.05,
            frequency=CouponFrequency.ANNUAL,
        ),
        # 50-year ultra-long bond with 25% coupon
        BondTermSheet(
            instrument_id="ULTRA_LONG_50Y",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2076, 6, 15),
            coupon_rate=0.25,
            frequency=CouponFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
        ),
    ]
    engine = BondPricingEngine()
    summary = engine.price_portfolio(bonds, snap, compute_krd=False)
    assert summary.bond_count == 2
    assert summary.halley_fallback_count == 0
    assert summary.results[0].clean_price_pct > 99.0
    assert summary.results[1].dirty_price_pct > 250.0


def test_invalid_term_sheets_rejected() -> None:
    with pytest.raises(ValidationError):
        BondTermSheet(
            instrument_id="BAD_DATES",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2025, 6, 15),
            coupon_rate=0.07,
        )
    with pytest.raises(ValidationError):
        BondTermSheet(
            instrument_id="BAD_ZERO",
            structure=BondStructure.ZERO_COUPON,
            issue_date=date(2025, 6, 15),
            maturity_date=date(2028, 6, 15),
            coupon_rate=0.05,
        )
    with pytest.raises(ValidationError):
        BondTermSheet(
            instrument_id="BAD_AMORT",
            structure=BondStructure.AMORTIZING,
            issue_date=date(2025, 6, 15),
            maturity_date=date(2028, 6, 15),
            coupon_rate=0.08,
            amortization_schedule=(
                AmortizationStep(payment_date=date(2026, 6, 15), principal_pct=0.6),
                AmortizationStep(payment_date=date(2027, 6, 15), principal_pct=0.6),
            ),
        )


def test_2000_bond_stress_batch() -> None:
    bonds, snap = generate_synthetic_portfolio(count=2000, seed=99)
    engine = BondPricingEngine()
    summary = engine.price_portfolio(bonds, snap, compute_krd=False, compute_z_spread=False)
    assert summary.bond_count == 2000
    assert summary.halley_fallback_count == 0
    for r in summary.results:
        assert r.dirty_price_pct > 0.0
        assert abs((r.clean_price_pct + r.accrued_interest_pct) - r.dirty_price_pct) < 1e-10
