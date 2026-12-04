"""Complex fixed-income term-sheet schemas with strict validation."""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.conventions.enums import (
    BondStructure,
    BusinessDayConvention,
    CouponFrequency,
    DayCountConvention,
    StubConvention,
)


class StepCoupon(BaseModel):
    """Scheduled coupon rate change effective from `effective_date`."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    coupon_rate: float = Field(ge=0.0, le=1.0)


class AmortizationStep(BaseModel):
    """Scheduled principal repayment percentage (of original face value)."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    principal_pct: float = Field(gt=0.0, le=1.0)


class EmbeddedOption(BaseModel):
    """Embedded issuer call or investor put schedule entry."""

    model_config = ConfigDict(frozen=True)

    option_type: Literal["CALL", "PUT"]
    exercise_date: date
    strike_price: float = Field(gt=0.0, description="Clean strike price per 100 face")
    notice_days: int = Field(default=0, ge=0)


class BondTermSheet(BaseModel):
    """Immutable, validated specification of a fixed-income security."""

    model_config = ConfigDict(frozen=True)

    instrument_id: str = Field(min_length=1)
    structure: BondStructure = BondStructure.FIXED_BULLET
    issue_date: date
    maturity_date: date
    face_value: float = Field(default=100.0, gt=0.0)
    redemption_price: float = Field(default=100.0, gt=0.0)
    coupon_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    frequency: CouponFrequency = CouponFrequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    calendar: str = "IN_MUMBAI"
    business_day_convention: BusinessDayConvention = (
        BusinessDayConvention.MODIFIED_FOLLOWING
    )
    accrual_adjusted: bool = False
    stub_convention: StubConvention = StubConvention.SHORT_FIRST
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    end_of_month: bool = True
    payment_lag_days: int = Field(default=0, ge=0, le=30)
    ex_div_days: int = Field(default=0, ge=0, le=60)
    ex_div_business_days: bool = True
    settlement_lag_days: int = Field(default=1, ge=0, le=10)

    # Complex structure schedules
    step_coupons: tuple[StepCoupon, ...] = ()
    amortization_schedule: tuple[AmortizationStep, ...] = ()
    equal_amortization: bool = False
    amortization_start_period: int = Field(default=1, ge=1)

    # Floating rate note parameters
    benchmark_index: Optional[str] = None
    spread_bps: float = 0.0
    floor_rate: Optional[float] = None
    cap_rate: Optional[float] = None
    leverage: float = Field(default=1.0, gt=0.0)

    # Embedded option parameters
    embedded_options: tuple[EmbeddedOption, ...] = ()

    # Credit & classification metadata
    currency: str = "INR"
    credit_rating: str = "AA"
    sector: str = "CORPORATE"
    spread_curve_id: Optional[str] = None

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> "BondTermSheet":
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"{self.instrument_id}: maturity_date ({self.maturity_date}) "
                f"must be after issue_date ({self.issue_date})"
            )
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError(
                    f"{self.instrument_id}: first_coupon_date must lie in (issue_date, maturity_date]"
                )
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError(
                    f"{self.instrument_id}: penultimate_coupon_date must lie in [issue_date, maturity_date)"
                )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValueError(
                f"{self.instrument_id}: first_coupon_date exceeds penultimate_coupon_date"
            )
        if self.structure == BondStructure.ZERO_COUPON:
            if self.coupon_rate != 0.0:
                raise ValueError(
                    f"{self.instrument_id}: ZERO_COUPON bond must have coupon_rate == 0.0"
                )
        elif self.frequency == CouponFrequency.ZERO and self.coupon_rate > 0.0:
            raise ValueError(
                f"{self.instrument_id}: CouponFrequency.ZERO requires coupon_rate == 0.0"
            )

        if self.amortization_schedule:
            total_pct = sum(step.principal_pct for step in self.amortization_schedule)
            if total_pct > 1.0 + 1e-9:
                raise ValueError(
                    f"{self.instrument_id}: amortization percentages sum to {total_pct:.6f} > 1.0"
                )
            for step in self.amortization_schedule:
                if not (self.issue_date < step.payment_date <= self.maturity_date):
                    raise ValueError(
                        f"{self.instrument_id}: amortization date {step.payment_date} out of range"
                    )

        if (
            self.floor_rate is not None
            and self.cap_rate is not None
            and self.floor_rate > self.cap_rate
        ):
            raise ValueError(
                f"{self.instrument_id}: floor_rate ({self.floor_rate}) exceeds cap_rate ({self.cap_rate})"
            )

        for opt in self.embedded_options:
            if not (self.issue_date < opt.exercise_date <= self.maturity_date):
                raise ValueError(
                    f"{self.instrument_id}: option exercise_date {opt.exercise_date} out of range"
                )

        return self
