"""Enumerations for fixed-income conventions and instrument structures."""

from enum import Enum, IntEnum


class DayCountConvention(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"
    BUS_252 = "BUS/252"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class CouponFrequency(IntEnum):
    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubConvention(str, Enum):
    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class CompoundingConvention(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    SIMPLE = "SIMPLE"


class InterpolationMethod(str, Enum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    MONOTONE_CUBIC = "MONOTONE_CUBIC"


class BondStructure(str, Enum):
    FIXED_BULLET = "FIXED_BULLET"
    ZERO_COUPON = "ZERO_COUPON"
    AMORTIZING = "AMORTIZING"
    STEP_UP = "STEP_UP"
    FLOATING_RATE = "FLOATING_RATE"
    CALLABLE = "CALLABLE"
    PUTTABLE = "PUTTABLE"
