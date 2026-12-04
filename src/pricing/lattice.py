"""Short-rate binomial lattice for callable/puttable embedded options and OAS."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Optional

import numpy as np

from src.conventions.calendar import HolidayCalendar
from src.conventions.daycount import year_fraction
from src.conventions.enums import DayCountConvention
from src.instruments.schedule import CashFlowSchedule
from src.instruments.term_sheet import BondTermSheet, EmbeddedOption
from src.market.curve import CreditSpreadCurve, YieldCurve


@dataclass(frozen=True, slots=True)
class LatticeOptionResult:
    """Lattice valuation output for option-embedded bonds."""

    option_free_dirty_pct: float
    option_adjusted_dirty_pct: float
    option_adjusted_clean_pct: float
    embedded_option_value_pct: float
    effective_duration: float
    effective_convexity: float
    oas_bps: Optional[float]


def _calibrate_normal_tree(
    curve: YieldCurve,
    credit_curve: CreditSpreadCurve,
    dt: float,
    n_steps: int,
    sigma_normal: float,
    t_offset: float,
) -> np.ndarray:
    """Calibrate an exact Ho-Lee / normal short-rate tree to the zero+credit curve.

    Short rate at step `i`, node `j`: `r[i, j] = alpha_i + sigma * sqrt(dt) * (2j - i)`.
    Exact closed-form drift `alpha_i` matches cumulative discount factors to ~1e-16.
    """
    rates = np.zeros((n_steps, n_steps), dtype=np.float64)
    q = np.zeros(n_steps + 1, dtype=np.float64)
    q[0] = 1.0

    df_curve_start = max(float(curve.discount_factors(t_offset)), 1e-18)
    spread_start = float(credit_curve.spread_at(t_offset))
    step_vol = sigma_normal * math.sqrt(dt)

    for i in range(n_steps):
        t_end = t_offset + (i + 1) * dt
        spread_end = float(credit_curve.spread_at(t_end))
        df_target = (
            float(curve.discount_factors(t_end)) / df_curve_start
        ) * math.exp(-(spread_end * t_end - spread_start * t_offset))

        j_idx = np.arange(i + 1, dtype=np.float64)
        spread_offsets = step_vol * (2.0 * j_idx - i)
        q_slice = q[: i + 1]
        weighted_exp = float(np.dot(q_slice, np.exp(-spread_offsets * dt)))
        alpha_i = -math.log(max(df_target / max(weighted_exp, 1e-18), 1e-18)) / dt

        r_nodes = alpha_i + spread_offsets
        rates[i, : i + 1] = r_nodes

        q_next = np.zeros(n_steps + 1, dtype=np.float64)
        half_q_disc = 0.5 * q_slice * np.exp(-r_nodes * dt)
        q_next[: i + 1] += half_q_disc
        q_next[1 : i + 2] += half_q_disc
        q = q_next

    return rates


def _backward_induct(
    rates: np.ndarray,
    dt: float,
    n_steps: int,
    cf_by_step: np.ndarray,
    call_strikes_dirty: dict[int, float],
    put_strikes_dirty: dict[int, float],
    oas_decimal: float = 0.0,
) -> float:
    """Backward induction on the short-rate tree with optional exercise constraints."""
    values = np.full(n_steps + 1, cf_by_step[n_steps], dtype=np.float64)

    for i in range(n_steps - 1, -1, -1):
        r_slice = rates[i, : i + 1] + oas_decimal
        disc = np.exp(-r_slice * dt)
        cont = 0.5 * (values[: i + 1] + values[1 : i + 2]) * disc + cf_by_step[i]

        if i in call_strikes_dirty:
            cont = np.minimum(cont, call_strikes_dirty[i] + cf_by_step[i])
        if i in put_strikes_dirty:
            cont = np.maximum(cont, put_strikes_dirty[i] + cf_by_step[i])
        values[: i + 1] = cont

    return float(values[0])


def price_callable_puttable_lattice(
    term_sheet: BondTermSheet,
    schedule: CashFlowSchedule,
    settlement_date: date,
    valuation_date: date,
    curve: YieldCurve,
    credit_curve: CreditSpreadCurve,
    short_rate_vol_bps: float = 85.0,
    calendar: Optional[HolidayCalendar] = None,
    n_steps: int = 64,
    market_dirty_price_pct: Optional[float] = None,
) -> LatticeOptionResult:
    """Price option-embedded bond via calibrated lognormal short-rate lattice."""
    scale = 100.0 / term_sheet.face_value
    t_settle = year_fraction(valuation_date, settlement_date, DayCountConvention.ACT_365F)
    t_mat = year_fraction(
        settlement_date, term_sheet.maturity_date, DayCountConvention.ACT_365F
    )
    if t_mat <= 1e-9:
        acc = float(schedule.accrued_interest(settlement_date, term_sheet, calendar=calendar)) * scale
        return LatticeOptionResult(
            option_free_dirty_pct=term_sheet.redemption_price,
            option_adjusted_dirty_pct=term_sheet.redemption_price,
            option_adjusted_clean_pct=term_sheet.redemption_price - acc,
            embedded_option_value_pct=0.0,
            effective_duration=0.0,
            effective_convexity=0.0,
            oas_bps=0.0 if market_dirty_price_pct is not None else None,
        )

    dt = t_mat / n_steps
    sigma = max(short_rate_vol_bps / 10_000.0, 1e-4)

    # Map future cash flows onto nearest tree steps
    cf_by_step = np.zeros(n_steps + 1, dtype=np.float64)
    active_p = schedule.find_accrual_period(settlement_date)
    for p in schedule.periods:
        if p.payment_date <= settlement_date:
            continue
        is_ex = (
            active_p is not None
            and p.period_index == active_p.period_index
            and schedule.is_ex_dividend(settlement_date, p)
        )
        cf_val = (p.principal_payment if is_ex else p.total_cash_flow) * scale
        t_cf = year_fraction(settlement_date, p.payment_date, DayCountConvention.ACT_365F)
        step_idx = min(n_steps, max(1, int(round(t_cf / dt))))
        cf_by_step[step_idx] += cf_val

    # Map call & put options to tree step with accrued interest added to clean strike
    call_strikes: dict[int, float] = {}
    put_strikes: dict[int, float] = {}
    for opt in term_sheet.embedded_options:
        if opt.exercise_date <= settlement_date or opt.exercise_date >= term_sheet.maturity_date:
            continue
        t_ex = year_fraction(settlement_date, opt.exercise_date, DayCountConvention.ACT_365F)
        step_idx = min(n_steps - 1, max(1, int(round(t_ex / dt))))
        ex_acc = float(
            schedule.accrued_interest(opt.exercise_date, term_sheet, calendar=calendar)
        ) * scale
        dirty_strike = opt.strike_price + ex_acc
        if opt.option_type == "CALL":
            call_strikes[step_idx] = min(call_strikes.get(step_idx, float("inf")), dirty_strike)
        else:
            put_strikes[step_idx] = max(put_strikes.get(step_idx, 0.0), dirty_strike)

    rates = _calibrate_normal_tree(curve, credit_curve, dt, n_steps, sigma, t_settle)
    v_bullet = _backward_induct(rates, dt, n_steps, cf_by_step, {}, {})
    v_opt = _backward_induct(rates, dt, n_steps, cf_by_step, call_strikes, put_strikes)

    acc_settle = float(
        schedule.accrued_interest(settlement_date, term_sheet, calendar=calendar)
    ) * scale
    clean_opt = v_opt - acc_settle

    # Effective duration & convexity via +/- 5bp parallel shift
    bump_bps = 5.0
    dy = bump_bps / 10_000.0
    rates_up = _calibrate_normal_tree(
        curve.shifted(parallel_bps=bump_bps), credit_curve, dt, n_steps, sigma, t_settle
    )
    rates_dn = _calibrate_normal_tree(
        curve.shifted(parallel_bps=-bump_bps), credit_curve, dt, n_steps, sigma, t_settle
    )
    v_up = _backward_induct(rates_up, dt, n_steps, cf_by_step, call_strikes, put_strikes)
    v_dn = _backward_induct(rates_dn, dt, n_steps, cf_by_step, call_strikes, put_strikes)
    eff_dur = (v_dn - v_up) / (2.0 * v_opt * dy) if v_opt > 1e-12 else 0.0
    eff_conv = (v_dn + v_up - 2.0 * v_opt) / (v_opt * dy * dy) if v_opt > 1e-12 else 0.0

    oas_bps: Optional[float] = None
    if market_dirty_price_pct is not None and market_dirty_price_pct > 0.0:
        # Brent/bisection solve for OAS in [-500bp, +2000bp]
        lo, hi = -0.05, 0.25
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            v_mid = _backward_induct(
                rates, dt, n_steps, cf_by_step, call_strikes, put_strikes, oas_decimal=mid
            )
            if abs(v_mid - market_dirty_price_pct) < 1e-7:
                lo = hi = mid
                break
            if v_mid > market_dirty_price_pct:
                lo = mid
            else:
                hi = mid
        oas_bps = 0.5 * (lo + hi) * 10_000.0

    return LatticeOptionResult(
        option_free_dirty_pct=v_bullet,
        option_adjusted_dirty_pct=v_opt,
        option_adjusted_clean_pct=clean_opt,
        embedded_option_value_pct=abs(v_bullet - v_opt),
        effective_duration=eff_dur,
        effective_convexity=eff_conv,
        oas_bps=oas_bps,
    )
