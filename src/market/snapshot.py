"""Immutable market data snapshot contract for deterministic pricing."""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from src.conventions.calendar import DEFAULT_CALENDAR_REGISTRY, HolidayCalendar
from src.conventions.enums import CompoundingConvention, InterpolationMethod
from src.market.curve import CreditSpreadCurve, YieldCurve


class CurveNode(BaseModel):
    """Single tenor/rate node in a yield curve."""

    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(ge=0.0)
    rate: float


class CurveSpec(BaseModel):
    """Serializable specification for a zero/benchmark yield curve."""

    model_config = ConfigDict(frozen=True)

    curve_id: str
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    interpolation: InterpolationMethod = InterpolationMethod.MONOTONE_CUBIC
    nodes: tuple[CurveNode, ...] = Field(min_length=1)

    def to_yield_curve(self) -> YieldCurve:
        return YieldCurve(
            curve_id=self.curve_id,
            tenors=[n.tenor_years for n in self.nodes],
            zero_rates=[n.rate for n in self.nodes],
            compounding=self.compounding,
            interpolation=self.interpolation,
        )


class MarketDataSnapshot(BaseModel):
    """Complete immutable market snapshot for deterministic batch evaluation."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str = "SNAPSHOT_DEFAULT"
    valuation_date: date
    default_curve_id: str = "INR_GSEC"
    curves: dict[str, CurveSpec] = Field(min_length=1)
    credit_spreads: dict[str, dict[float, float]] = Field(default_factory=dict)
    benchmark_fixings: dict[str, float] = Field(default_factory=dict)
    short_rate_vol_bps: float = Field(default=85.0, ge=0.0)
    custom_holidays: dict[str, tuple[date, ...]] = Field(default_factory=dict)
    market_clean_prices: dict[str, float] = Field(default_factory=dict)

    def build_yield_curves(self) -> dict[str, YieldCurve]:
        return {k: spec.to_yield_curve() for k, spec in sorted(self.curves.items())}

    def build_credit_curve(
        self,
        spread_curve_id: Optional[str],
        credit_rating: str,
    ) -> CreditSpreadCurve:
        if spread_curve_id and spread_curve_id in self.credit_spreads:
            return CreditSpreadCurve.from_bps_dict(
                spread_curve_id, self.credit_spreads[spread_curve_id]
            )
        if credit_rating in self.credit_spreads:
            return CreditSpreadCurve.from_bps_dict(
                credit_rating, self.credit_spreads[credit_rating]
            )
        return CreditSpreadCurve.from_bps_dict("ZERO", {})

    def get_calendar(self, calendar_name: str) -> HolidayCalendar:
        extra = self.custom_holidays.get(calendar_name.upper(), ())
        return DEFAULT_CALENDAR_REGISTRY.get(calendar_name, extra_holidays=extra)
