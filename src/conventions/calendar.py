"""Deterministic business-day calendars, date rolling, and EOM arithmetic."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import calendar as py_calendar
from datetime import date, timedelta
from typing import Iterable

from src.conventions.enums import BusinessDayConvention


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    _, last_day = py_calendar.monthrange(d.year, d.month)
    return d.day == last_day


def end_of_month(year: int, month: int) -> date:
    """Return the last calendar day of `(year, month)`."""
    _, last_day = py_calendar.monthrange(year, month)
    return date(year, month, last_day)


def add_months_eom(d: date, months: int, preserve_eom: bool = True) -> date:
    """Shift date `d` by `months` (positive or negative), optionally preserving EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    _, last_day = py_calendar.monthrange(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        return date(target_year, target_month, last_day)
    return date(target_year, target_month, min(d.day, last_day))


def _weekdays_in_half_open(start_ord: int, end_ord: int) -> int:
    """Count Monday..Friday days in `[start_ord, end_ord)` in O(1) time.

    Python `date.toordinal()` maps 0001-01-01 (Monday) -> ordinal 1,
    so `(ordinal - 1) % 7` is `0` for Mon .. `4` for Fri, `5` Sat, `6` Sun.
    """
    if end_ord <= start_ord:
        return 0
    total_days = end_ord - start_ord
    full_weeks, rem = divmod(total_days, 7)
    count = full_weeks * 5
    start_wd = (start_ord - 1) % 7
    for offset in range(rem):
        if (start_wd + offset) % 7 < 5:
            count += 1
    return count


class HolidayCalendar:
    """Immutable, deterministic holiday calendar backed by sorted ordinal arrays."""

    def __init__(
        self,
        name: str,
        holidays: Iterable[date] = (),
        weekend_days: tuple[int, ...] = (5, 6),
    ) -> None:
        self.name = name
        self.weekend_days = frozenset(weekend_days)
        holiday_set = frozenset(holidays)
        self._holiday_set = holiday_set
        # Store weekday-only holiday ordinals sorted for O(log H) range counting.
        self._weekday_holiday_ords = sorted(
            d.toordinal() for d in holiday_set if d.weekday() not in self.weekend_days
        )

    def is_weekend(self, d: date) -> bool:
        return d.weekday() in self.weekend_days

    def is_holiday(self, d: date) -> bool:
        return d in self._holiday_set

    def is_business_day(self, d: date) -> bool:
        return not (self.is_weekend(d) or self.is_holiday(d))

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Roll `d` according to the specified business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention in (
            BusinessDayConvention.FOLLOWING,
            BusinessDayConvention.MODIFIED_FOLLOWING,
        ):
            rolled = d + timedelta(days=1)
            while not self.is_business_day(rolled):
                rolled += timedelta(days=1)
            if (
                convention == BusinessDayConvention.MODIFIED_FOLLOWING
                and rolled.month != d.month
            ):
                rolled = d - timedelta(days=1)
                while not self.is_business_day(rolled):
                    rolled -= timedelta(days=1)
            return rolled

        if convention in (
            BusinessDayConvention.PRECEDING,
            BusinessDayConvention.MODIFIED_PRECEDING,
        ):
            rolled = d - timedelta(days=1)
            while not self.is_business_day(rolled):
                rolled -= timedelta(days=1)
            if (
                convention == BusinessDayConvention.MODIFIED_PRECEDING
                and rolled.month != d.month
            ):
                rolled = d + timedelta(days=1)
                while not self.is_business_day(rolled):
                    rolled += timedelta(days=1)
            return rolled

        raise ValueError(f"Unsupported business-day convention: {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        """Advance or rewind `d` by `n` business days."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        curr = d
        while remaining > 0:
            curr += timedelta(days=step)
            if self.is_business_day(curr):
                remaining -= 1
        return curr

    def business_days_between(self, start: date, end: date) -> int:
        """Count business days in `[start, end)`. Raises if `end < start`."""
        if end < start:
            raise ValueError(f"end date {end} precedes start date {start}")
        if end == start:
            return 0
        s_ord = start.toordinal()
        e_ord = end.toordinal()
        if self.weekend_days == frozenset((5, 6)):
            base = _weekdays_in_half_open(s_ord, e_ord)
        else:
            base = sum(
                1
                for ord_i in range(s_ord, e_ord)
                if date.fromordinal(ord_i).weekday() not in self.weekend_days
            )
        lo = bisect_left(self._weekday_holiday_ords, s_ord)
        hi = bisect_left(self._weekday_holiday_ords, e_ord)
        return base - (hi - lo)


class CalendarRegistry:
    """Registry of standard and dynamically supplied calendars."""

    def __init__(self) -> None:
        self._calendars: dict[str, HolidayCalendar] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        self.register(HolidayCalendar("WEEKEND_ONLY"))
        self.register(
            HolidayCalendar(
                "TARGET",
                holidays=_generate_fixed_holidays(
                    2000, 2080, [(1, 1), (5, 1), (12, 25), (12, 26)]
                ),
            )
        )
        # Indian fixed-income baseline national holidays (Republic Day, Independence Day, Gandhi Jayanti)
        # Additional dynamic holidays can be injected at runtime via MarketDataSnapshot.
        self.register(
            HolidayCalendar(
                "IN_MUMBAI",
                holidays=_generate_fixed_holidays(
                    2000, 2080, [(1, 26), (5, 1), (8, 15), (10, 2), (12, 25)]
                ),
            )
        )
        self.register(
            HolidayCalendar(
                "US_NYSE",
                holidays=_generate_fixed_holidays(
                    2000, 2080, [(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)]
                ),
            )
        )
        self.register(
            HolidayCalendar(
                "UK_LON",
                holidays=_generate_fixed_holidays(
                    2000, 2080, [(1, 1), (12, 25), (12, 26)]
                ),
            )
        )

    def register(self, cal: HolidayCalendar) -> None:
        self._calendars[cal.name.upper()] = cal

    def get(
        self,
        name: str,
        extra_holidays: Iterable[date] = (),
    ) -> HolidayCalendar:
        key = name.upper()
        base = self._calendars.get(key)
        if base is None:
            base = HolidayCalendar(key)
        extra = tuple(extra_holidays)
        if not extra:
            return base
        return HolidayCalendar(
            name=f"{base.name}+CUSTOM",
            holidays=base._holiday_set.union(extra),
            weekend_days=tuple(sorted(base.weekend_days)),
        )


def _generate_fixed_holidays(
    start_year: int, end_year: int, month_days: list[tuple[int, int]]
) -> list[date]:
    out: list[date] = []
    for y in range(start_year, end_year + 1):
        for m, d in month_days:
            out.append(date(y, m, d))
    return out


DEFAULT_CALENDAR_REGISTRY = CalendarRegistry()
