"""Unit and invariant tests for price elasticity of demand & clearing solver."""

import math

import pytest

from src.demand.elasticity import (
    DemandCurveType,
    DemandOrderLevel,
    DemandScheduleSpec,
    analyze_demand_elasticity,
    arc_elasticity,
    evaluate_demand_quantity,
    point_price_elasticity,
    solve_clearing_price,
)


@pytest.mark.parametrize(
    "spec",
    [
        DemandScheduleSpec(
            instrument_id="ISO",
            curve_type=DemandCurveType.ISOELASTIC,
            target_quantity=150.0,
            reference_price_pct=100.0,
            reference_quantity=120.0,
            price_elasticity=-2.8,
        ),
        DemandScheduleSpec(
            instrument_id="LOGIT",
            curve_type=DemandCurveType.LOGISTIC_BOOK,
            target_quantity=250.0,
            reference_price_pct=100.5,
            max_quantity=500.0,
            logistic_steepness=18.0,
        ),
        DemandScheduleSpec(
            instrument_id="BOOK",
            curve_type=DemandCurveType.ORDER_BOOK,
            target_quantity=220.0,
            orders=(
                DemandOrderLevel(limit_clean_price_pct=102.0, quantity=80.0),
                DemandOrderLevel(limit_clean_price_pct=101.0, quantity=120.0),
                DemandOrderLevel(limit_clean_price_pct=100.0, quantity=150.0),
                DemandOrderLevel(limit_clean_price_pct=99.0, quantity=200.0),
            ),
        ),
    ],
)
def test_law_of_demand_and_clearing_round_trip(spec: DemandScheduleSpec) -> None:
    prices = [98.0, 99.5, 100.0, 100.5, 101.5, 102.5]
    quantities = [evaluate_demand_quantity(spec, p) for p in prices]
    # Law of demand: monotonically non-increasing in price
    assert all(quantities[i] >= quantities[i + 1] - 1e-12 for i in range(len(prices) - 1))

    p_clear = solve_clearing_price(spec)
    q_clear = evaluate_demand_quantity(spec, p_clear)
    assert abs(q_clear - spec.target_quantity) < 1e-6


def test_isoelastic_exact_point_and_yield_semi_elasticity() -> None:
    spec = DemandScheduleSpec(
        instrument_id="ISO_EXACT",
        curve_type=DemandCurveType.ISOELASTIC,
        target_quantity=100.0,
        reference_price_pct=100.0,
        reference_quantity=100.0,
        price_elasticity=-3.5,
    )
    assert abs(point_price_elasticity(spec, 98.0) - (-3.5)) < 1e-12
    # Arc elasticity converges to point elasticity on narrow bands
    p1, p2 = 99.99, 100.01
    eps_arc = arc_elasticity(
        p1, evaluate_demand_quantity(spec, p1), p2, evaluate_demand_quantity(spec, p2)
    )
    assert abs(eps_arc - (-3.5)) < 1e-6

    res = analyze_demand_elasticity(
        spec,
        fair_clean_price_pct=101.0,
        fair_ytm=0.075,
        modified_duration=4.5,
    )
    assert abs(res.yield_semi_elasticity - (3.5 * 4.5)) < 1e-9
    assert res.proceeds_elasticity == pytest.approx(-2.5, abs=1e-9)
    assert res.regime == "ELASTIC"


def test_order_book_oversubscribed_vs_undersubscribed_clearing() -> None:
    orders = (
        DemandOrderLevel(limit_clean_price_pct=101.5, quantity=100.0),
        DemandOrderLevel(limit_clean_price_pct=100.5, quantity=150.0),
        DemandOrderLevel(limit_clean_price_pct=99.5, quantity=200.0),
    )
    # Fair price = 100.5 -> cumulative demand = 250
    over_spec = DemandScheduleSpec(
        instrument_id="OVER",
        curve_type=DemandCurveType.ORDER_BOOK,
        target_quantity=150.0,
        orders=orders,
    )
    under_spec = DemandScheduleSpec(
        instrument_id="UNDER",
        curve_type=DemandCurveType.ORDER_BOOK,
        target_quantity=350.0,
        orders=orders,
    )
    res_over = analyze_demand_elasticity(over_spec, 100.5, 0.08, 4.0)
    res_under = analyze_demand_elasticity(under_spec, 100.5, 0.08, 4.0)
    assert res_over.price_impact_pct > 0.0
    assert res_over.bid_to_cover_ratio > 1.0
    assert res_under.price_impact_pct < 0.0
    assert res_under.bid_to_cover_ratio < 1.0
