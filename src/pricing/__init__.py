"""High-precision scalar, lattice, and vectorized bond pricing kernels."""

from src.pricing.decimal_kernel import (
    DecimalValuationResult,
    dirty_price_from_yield_decimal,
    price_from_yield_decimal,
    risk_metrics_from_yield_decimal,
    solve_ytm_decimal,
)
from src.pricing.engine import BondPricingEngine, BondValuationResult, PortfolioValuationSummary
from src.pricing.lattice import LatticeOptionResult, price_callable_puttable_lattice
from src.pricing.vector_kernel import VectorBatchInput, VectorBatchOutput, VectorPricingKernel

__all__ = [
    "BondPricingEngine",
    "BondValuationResult",
    "DecimalValuationResult",
    "LatticeOptionResult",
    "PortfolioValuationSummary",
    "VectorBatchInput",
    "VectorBatchOutput",
    "VectorPricingKernel",
    "dirty_price_from_yield_decimal",
    "price_callable_puttable_lattice",
    "price_from_yield_decimal",
    "risk_metrics_from_yield_decimal",
    "solve_ytm_decimal",
]
