"""High-throughput deterministic benchmark harness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
import time

import numpy as np

from src.conventions.enums import BondStructure, CouponFrequency, DayCountConvention
from src.instruments.schedule import generate_schedule
from src.instruments.term_sheet import BondTermSheet
from src.market.snapshot import CurveNode, CurveSpec, MarketDataSnapshot
from src.pricing.engine import BondPricingEngine
from src.pricing.vector_kernel import VectorPricingKernel, pack_batch_inputs


@dataclass(frozen=True, slots=True)
class BenchmarkMetrics:
    """Latency percentiles and throughput statistics."""

    bond_count: int
    repeats: int
    mean_total_ms: float
    kernel_p50_ms: float
    kernel_p95_ms: float
    kernel_p99_ms: float
    end_to_end_bonds_per_sec: float
    kernel_bonds_per_sec: float
    halley_fallback_count: int


def generate_synthetic_portfolio(
    count: int,
    valuation_date: date = date(2026, 6, 15),
    seed: int = 42,
) -> tuple[list[BondTermSheet], MarketDataSnapshot]:
    """Deterministically generate `count` diverse bonds using a seeded RNG."""
    rng = np.random.default_rng(seed)
    snapshot = MarketDataSnapshot(
        snapshot_id="BENCHMARK_SNAPSHOT",
        valuation_date=valuation_date,
        default_curve_id="INR_GSEC",
        curves={
            "INR_GSEC": CurveSpec(
                curve_id="INR_GSEC",
                nodes=(
                    CurveNode(tenor_years=0.25, rate=0.0645),
                    CurveNode(tenor_years=1.0, rate=0.0665),
                    CurveNode(tenor_years=2.0, rate=0.0680),
                    CurveNode(tenor_years=5.0, rate=0.0705),
                    CurveNode(tenor_years=10.0, rate=0.0722),
                    CurveNode(tenor_years=20.0, rate=0.0735),
                    CurveNode(tenor_years=30.0, rate=0.0740),
                ),
            )
        },
        credit_spreads={
            "AAA": {1.0: 35.0, 5.0: 52.0, 10.0: 68.0},
            "AA": {1.0: 75.0, 5.0: 110.0, 10.0: 140.0},
            "A": {1.0: 145.0, 5.0: 195.0, 10.0: 240.0},
        },
    )

    freqs = (
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMI_ANNUAL,
        CouponFrequency.QUARTERLY,
    )
    day_counts = (
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.ACT_ACT_ICMA,
    )
    ratings = ("AAA", "AA", "A")

    bonds: list[BondTermSheet] = []
    for i in range(count):
        tenor_years = int(rng.integers(1, 16))
        issue_offset = int(rng.integers(30, 730))
        issue_d = valuation_date - timedelta(days=issue_offset)
        mat_d = date(valuation_date.year + tenor_years, valuation_date.month, min(valuation_date.day, 28))
        is_zero = (i % 10 == 0)
        freq = CouponFrequency.ZERO if is_zero else freqs[int(rng.integers(0, len(freqs)))]
        dc = day_counts[int(rng.integers(0, len(day_counts)))]
        cpn = 0.0 if is_zero else round(float(rng.uniform(0.055, 0.115)), 4)
        bonds.append(
            BondTermSheet(
                instrument_id=f"SYNTH_{i:06d}",
                structure=BondStructure.ZERO_COUPON if is_zero else BondStructure.FIXED_BULLET,
                issue_date=issue_d,
                maturity_date=mat_d,
                face_value=100.0,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                calendar="IN_MUMBAI",
                credit_rating=ratings[int(rng.integers(0, len(ratings)))],
            )
        )
    return bonds, snapshot


def run_throughput_benchmark(count: int = 10_000, repeats: int = 5) -> BenchmarkMetrics:
    """Measure end-to-end portfolio valuation and vectorized kernel latency."""
    bonds, snapshot = generate_synthetic_portfolio(count=count)
    engine = BondPricingEngine()

    # Warm-up pass + pre-pack schedule for pure kernel timing
    curves = snapshot.build_yield_curves()
    default_curve = curves[snapshot.default_curve_id]
    cal = snapshot.get_calendar("IN_MUMBAI")
    settle = cal.add_business_days(snapshot.valuation_date, 1)

    t0_e2e = time.perf_counter()
    summary = engine.price_portfolio(bonds, snapshot, compute_krd=False, compute_z_spread=False)
    e2e_sec = time.perf_counter() - t0_e2e

    items = [(ts, generate_schedule(ts, calendar=cal), cal) for ts in bonds]
    settles = [settle] * count
    raw_batch = pack_batch_inputs(items, settles, snapshot.valuation_date)
    df_mat = engine._compute_discount_matrix(raw_batch, bonds, settles, snapshot, curves)
    packed = type(raw_batch)(
        instrument_ids=raw_batch.instrument_ids,
        cf_matrix=raw_batch.cf_matrix,
        weights_matrix=raw_batch.weights_matrix,
        t_curve_matrix=raw_batch.t_curve_matrix,
        valid_mask=raw_batch.valid_mask,
        comp_freq=raw_batch.comp_freq,
        accrued_pct=raw_batch.accrued_pct,
        df_matrix=df_mat,
    )

    kernel_times_ms: list[float] = []
    fb_count = summary.halley_fallback_count
    # Run multiple kernel evaluations to get stable p50/p95/p99 percentiles
    n_kernel_runs = max(repeats * 4, 15)
    for _ in range(n_kernel_runs):
        t_start = time.perf_counter()
        out = VectorPricingKernel.evaluate_from_discount_factors(packed)
        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        kernel_times_ms.append(t_elapsed_ms)
        fb_count = out.fallback_count

    arr = np.asarray(kernel_times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_kernel_sec = float(np.mean(arr)) / 1000.0
    _ = default_curve

    return BenchmarkMetrics(
        bond_count=count,
        repeats=n_kernel_runs,
        mean_total_ms=e2e_sec * 1000.0,
        kernel_p50_ms=p50,
        kernel_p95_ms=p95,
        kernel_p99_ms=p99,
        end_to_end_bonds_per_sec=count / max(e2e_sec, 1e-9),
        kernel_bonds_per_sec=count / max(mean_kernel_sec, 1e-9),
        halley_fallback_count=fb_count,
    )
