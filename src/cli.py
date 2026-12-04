"""Command-line interface for deterministic bond pricing, elasticity, and benchmarking."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table
import typer

from src.benchmark import run_throughput_benchmark
from src.demand.elasticity import DemandElasticityResult, analyze_demand_elasticity
from src.instruments.schedule import generate_schedule
from src.io import canonical_json_bytes, compute_payload_sha256, load_evaluation_bundle
from src.pricing.decimal_kernel import build_decimal_period_weights, dirty_price_from_yield_decimal
from src.pricing.engine import BondPricingEngine

app = typer.Typer(
    name="bond-pricer",
    help="High-Precision Deterministic Bond Pricing & Demand Elasticity Engine",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    input_path: Path = typer.Option(
        Path("data/sample_evaluation.json"),
        "--input",
        "-i",
        help="Path to market data, term sheets, and demand schedules JSON.",
    ),
    output_path: Path = typer.Option(
        Path("output/evaluation_report.json"),
        "--output",
        "-o",
        help="Path to write deterministic JSON valuation report.",
    ),
    benchmark_count: int = typer.Option(
        10_000,
        "--benchmark-count",
        "-b",
        help="Number of synthetic bonds for high-throughput benchmark (0 to skip).",
    ),
    krd: bool = typer.Option(
        True,
        "--krd/--no-krd",
        help="Compute key-rate durations for all evaluated bonds.",
    ),
) -> None:
    """Run end-to-end bond pricing, parity verification, demand elasticity, and benchmark."""
    bundle = load_evaluation_bundle(input_path)
    engine = BondPricingEngine()
    summary = engine.price_portfolio(
        list(bundle.bonds),
        bundle.market_data,
        compute_krd=krd,
        compute_z_spread=True,
    )

    # Decimal parity audit on all non-option bonds
    max_parity_diff = 0.0
    for ts, res in zip(bundle.bonds, summary.results):
        if ts.embedded_options:
            continue
        cal = bundle.market_data.get_calendar(ts.calendar)
        curves = bundle.market_data.build_yield_curves()
        curve = curves.get(ts.spread_curve_id or "", curves[bundle.market_data.default_curve_id])
        sched = engine._build_schedule_with_forwards(ts, bundle.market_data, cal, curve)
        cfs, weights, comp_f = build_decimal_period_weights(
            ts, sched, res.settlement_date, calendar=cal
        )
        dec_dirty = float(
            dirty_price_from_yield_decimal(cfs, weights, comp_f, Decimal(str(res.ytm)))
        )
        max_parity_diff = max(max_parity_diff, abs(dec_dirty - res.dirty_price_pct))

    # Price Elasticity of Demand analytics
    result_by_id = {r.instrument_id: r for r in summary.results}
    bond_by_id = {b.instrument_id: b for b in bundle.bonds}
    curves = bundle.market_data.build_yield_curves()
    default_curve = curves[bundle.market_data.default_curve_id]
    demand_results: list[DemandElasticityResult] = []
    for d_spec in bundle.demand_schedules:
        val_res = result_by_id.get(d_spec.instrument_id)
        ts = bond_by_id.get(d_spec.instrument_id)
        if val_res is None or ts is None:
            continue
        cal = bundle.market_data.get_calendar(ts.calendar)
        curve = curves.get(ts.spread_curve_id or "", default_curve)
        sched = engine._build_schedule_with_forwards(ts, bundle.market_data, cal, curve)
        demand_results.append(
            analyze_demand_elasticity(
                d_spec,
                fair_clean_price_pct=val_res.clean_price_pct,
                fair_ytm=val_res.ytm,
                modified_duration=val_res.modified_duration,
                term_sheet=ts,
                schedule=sched,
                settlement_date=val_res.settlement_date,
                calendar=cal,
            )
        )

    bench_metrics = (
        run_throughput_benchmark(count=benchmark_count, repeats=5)
        if benchmark_count > 0
        else None
    )

    payload = {
        "valuation_summary": summary,
        "decimal_vector_max_parity_diff_pct": max_parity_diff,
        "demand_elasticity": demand_results,
        "benchmark": bench_metrics,
    }
    digest = compute_payload_sha256(payload)
    full_report = {"sha256_digest": digest, **payload}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(canonical_json_bytes(full_report))

    # Rich CLI presentation
    val_table = Table(
        title=f"Bond Pricing Engine — Snapshot {summary.snapshot_id} (Val Date: {summary.valuation_date})"
    )
    val_table.add_column("Instrument", style="cyan", no_wrap=True)
    val_table.add_column("Structure", style="magenta")
    val_table.add_column("Clean %", justify="right")
    val_table.add_column("Accrued %", justify="right")
    val_table.add_column("Dirty %", justify="right")
    val_table.add_column("YTM %", justify="right")
    val_table.add_column("YTW %", justify="right")
    val_table.add_column("ModDur", justify="right")
    val_table.add_column("Z-Spd(bp)", justify="right")
    val_table.add_column("OAS(bp)", justify="right")

    for r in summary.results:
        val_table.add_row(
            r.instrument_id,
            r.structure,
            f"{r.clean_price_pct:.4f}",
            f"{r.accrued_interest_pct:.4f}",
            f"{r.dirty_price_pct:.4f}",
            f"{r.ytm * 100:.4f}",
            f"{r.ytw * 100:.4f}",
            f"{(r.effective_duration if r.effective_duration is not None else r.modified_duration):.4f}",
            f"{r.z_spread_bps:.1f}" if r.z_spread_bps is not None else "-",
            f"{r.oas_bps:.1f}" if r.oas_bps is not None else "-",
        )
    console.print(val_table)

    if demand_results:
        dem_table = Table(title="Price Elasticity of Demand & Market Clearing")
        dem_table.add_column("Instrument", style="cyan")
        dem_table.add_column("Curve Type")
        dem_table.add_column("Fair Clean%", justify="right")
        dem_table.add_column("Clear Clean%", justify="right")
        dem_table.add_column("Impact %", justify="right")
        dem_table.add_column("Concession(bp)", justify="right")
        dem_table.add_column("Point Elas", justify="right")
        dem_table.add_column("Bid/Cover", justify="right")
        dem_table.add_column("Regime")

        for d in demand_results:
            dem_table.add_row(
                d.instrument_id,
                d.curve_type,
                f"{d.fair_clean_price_pct:.4f}",
                f"{d.clearing_clean_price_pct:.4f}",
                f"{d.price_impact_pct:+.4f}",
                f"{d.yield_concession_bps:+.2f}" if d.yield_concession_bps is not None else "-",
                f"{d.point_price_elasticity:.3f}",
                f"{d.bid_to_cover_ratio:.2f}x",
                d.regime,
            )
        console.print(dem_table)

    console.print(
        f"[bold green]Decimal vs Vector Max Parity Diff:[/bold green] {max_parity_diff:.3e} per 100 face"
    )
    console.print(f"[bold green]Deterministic SHA-256 Digest:[/bold green] {digest}")
    if bench_metrics is not None:
        console.print(
            f"[bold cyan]Benchmark ({bench_metrics.bond_count:,} bonds):[/bold cyan] "
            f"E2E={bench_metrics.mean_total_ms:.1f} ms ({bench_metrics.end_to_end_bonds_per_sec:,.0f} bonds/s) | "
            f"Kernel p50={bench_metrics.kernel_p50_ms:.2f} ms, p95={bench_metrics.kernel_p95_ms:.2f} ms, "
            f"p99={bench_metrics.kernel_p99_ms:.2f} ms ({bench_metrics.kernel_bonds_per_sec:,.0f} bonds/s)"
        )
    console.print(f"Report written to [bold]{output_path}[/bold]")


@app.command()
def benchmark(
    count: int = typer.Option(10_000, "--count", "-c", help="Number of synthetic bonds."),
    repeats: int = typer.Option(5, "--repeats", "-r", help="Benchmark repeats."),
) -> None:
    """Run standalone vectorized throughput and latency percentile benchmark."""
    m = run_throughput_benchmark(count=count, repeats=repeats)
    console.print(
        f"Bonds={m.bond_count:,} | E2E={m.mean_total_ms:.2f} ms ({m.end_to_end_bonds_per_sec:,.0f} bonds/s) | "
        f"Kernel p50={m.kernel_p50_ms:.3f} ms, p95={m.kernel_p95_ms:.3f} ms, p99={m.kernel_p99_ms:.3f} ms "
        f"({m.kernel_bonds_per_sec:,.0f} bonds/s) | Fallbacks={m.halley_fallback_count}"
    )


if __name__ == "__main__":
    app()
