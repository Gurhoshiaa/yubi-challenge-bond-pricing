"""High-throughput vectorized NumPy kernel for batch bond pricing & YTM solving."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from src.conventions.calendar import HolidayCalendar
from src.conventions.daycount import year_fraction
from src.conventions.enums import BondStructure, CouponFrequency
from src.instruments.schedule import CashFlowSchedule
from src.instruments.term_sheet import BondTermSheet


@dataclass(frozen=True, slots=True)
class VectorBatchInput:
    """Structure-of-Arrays (SoA) padded cash-flow representation for `N` bonds."""

    instrument_ids: tuple[str, ...]
    cf_matrix: np.ndarray  # (N, M) float64 cash flows per 100 face
    weights_matrix: np.ndarray  # (N, M) float64 compounding period weights w_j
    t_curve_matrix: np.ndarray  # (N, M) float64 time-to-CF from valuation date (ACT/365F)
    valid_mask: np.ndarray  # (N, M) bool mask for active cash flows
    comp_freq: np.ndarray  # (N,) float64 compounding frequency m
    accrued_pct: np.ndarray  # (N,) float64 accrued interest per 100 face
    df_matrix: np.ndarray  # (N, M) float64 credit-adjusted discount factors from settle


@dataclass(frozen=True, slots=True)
class VectorBatchOutput:
    """Vectorized valuation and risk output across `N` bonds."""

    instrument_ids: tuple[str, ...]
    dirty_price_pct: np.ndarray
    clean_price_pct: np.ndarray
    accrued_interest_pct: np.ndarray
    ytm: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    dv01_per_100: np.ndarray
    convexity: np.ndarray
    fallback_count: int


def pack_batch_inputs(
    items: list[tuple[BondTermSheet, CashFlowSchedule, Optional[HolidayCalendar]]],
    settlement_dates: list[date],
    valuation_date: date,
    df_matrices: Optional[np.ndarray] = None,
) -> VectorBatchInput:
    """Pack heterogeneous schedules into cache-friendly padded `(N, M)` SoA matrices."""
    n = len(items)
    if n == 0:
        empty_2d = np.zeros((0, 0), dtype=np.float64)
        empty_1d = np.zeros((0,), dtype=np.float64)
        return VectorBatchInput(
            instrument_ids=(),
            cf_matrix=empty_2d,
            weights_matrix=empty_2d,
            t_curve_matrix=empty_2d,
            valid_mask=np.zeros((0, 0), dtype=bool),
            comp_freq=empty_1d,
            accrued_pct=empty_1d,
            df_matrix=empty_2d,
        )

    max_cf = max(len(sched.periods) for _, sched, _ in items)
    cf_mat = np.zeros((n, max_cf), dtype=np.float64)
    w_mat = np.zeros((n, max_cf), dtype=np.float64)
    t_mat = np.zeros((n, max_cf), dtype=np.float64)
    mask = np.zeros((n, max_cf), dtype=bool)
    freqs = np.zeros(n, dtype=np.float64)
    accrued = np.zeros(n, dtype=np.float64)
    ids: list[str] = []

    val_ord = valuation_date.toordinal()

    for i, ((ts, sched, cal), settle) in enumerate(zip(items, settlement_dates)):
        ids.append(ts.instrument_id)
        freq = int(ts.frequency)
        comp_f = float(freq if freq > 0 else int(CouponFrequency.SEMI_ANNUAL))
        freqs[i] = comp_f
        scale = 100.0 / ts.face_value
        acc_val = float(sched.accrued_interest(settle, ts, calendar=cal, use_decimal=False))
        accrued[i] = acc_val * scale

        if ts.structure == BondStructure.ZERO_COUPON or ts.frequency == CouponFrequency.ZERO:
            last_p = sched.periods[-1]
            if last_p.payment_date > settle:
                t_mat_yr = year_fraction(settle, last_p.payment_date, ts.day_count, calendar=cal, is_maturity=True)
                cf_mat[i, 0] = last_p.total_cash_flow * scale
                w_mat[i, 0] = t_mat_yr * comp_f
                t_mat[i, 0] = max(0.0, (last_p.payment_date.toordinal() - val_ord) / 365.0)
                mask[i, 0] = True
            continue

        active_p = sched.find_accrual_period(settle)
        cum_w = 0.0
        col = 0
        for p in sched.periods:
            if p.payment_date <= settle:
                continue
            is_ex = (
                active_p is not None
                and p.period_index == active_p.period_index
                and sched.is_ex_dividend(settle, p)
            )
            cf_pct = (p.principal_payment if is_ex else p.total_cash_flow) * scale
            if p.accrual_start <= settle < p.accrual_end:
                rem_dcf = year_fraction(
                    settle,
                    p.accrual_end,
                    ts.day_count,
                    ref_start=p.ref_start,
                    ref_end=p.ref_end,
                    frequency=int(comp_f),
                    calendar=cal,
                    is_maturity=(p.accrual_end == ts.maturity_date),
                )
                step_w = rem_dcf * comp_f
            elif settle < p.accrual_start:
                step_w = p.day_count_fraction * comp_f
            else:
                lag_dcf = year_fraction(settle, p.payment_date, ts.day_count, calendar=cal)
                step_w = lag_dcf * comp_f

            cum_w += step_w
            if cf_pct != 0.0:
                cf_mat[i, col] = cf_pct
                w_mat[i, col] = cum_w
                t_mat[i, col] = max(0.0, (p.payment_date.toordinal() - val_ord) / 365.0)
                mask[i, col] = True
                col += 1

    df_mat = df_matrices if df_matrices is not None else np.ones_like(cf_mat)
    return VectorBatchInput(
        instrument_ids=tuple(ids),
        cf_matrix=cf_mat,
        weights_matrix=w_mat,
        t_curve_matrix=t_mat,
        valid_mask=mask,
        comp_freq=freqs,
        accrued_pct=accrued,
        df_matrix=df_mat,
    )


class VectorPricingKernel:
    """Stateless vectorized NumPy pricing, Halley YTM solver, and risk analytics."""

    @staticmethod
    def price_from_discount_factors(batch: VectorBatchInput) -> np.ndarray:
        """Compute curve-discounted dirty price per 100 face for all `N` bonds."""
        if batch.cf_matrix.size == 0:
            return np.zeros((0,), dtype=np.float64)
        pvs = np.where(batch.valid_mask, batch.cf_matrix * batch.df_matrix, 0.0)
        return np.sum(pvs, axis=1)

    @staticmethod
    def dirty_price_from_yield(
        cf_matrix: np.ndarray,
        weights_matrix: np.ndarray,
        valid_mask: np.ndarray,
        comp_freq: np.ndarray,
        ytm: np.ndarray,
    ) -> np.ndarray:
        """Vectorized dirty price from annualized yield array `ytm` of shape `(N,)`."""
        base = (1.0 + ytm / comp_freq)[:, None]
        if np.any(base <= 0.0):
            raise ValueError("Yield implies non-positive compounding base (1 + y/m <= 0)")
        # Avoid pow(0, 0) / negative base on masked cells by keeping valid_mask safe
        safe_w = np.where(valid_mask, weights_matrix, 0.0)
        pvs = np.where(valid_mask, cf_matrix * np.power(base, -safe_w), 0.0)
        return np.sum(pvs, axis=1)

    @staticmethod
    def solve_ytm_halley(
        cf_matrix: np.ndarray,
        weights_matrix: np.ndarray,
        valid_mask: np.ndarray,
        comp_freq: np.ndarray,
        target_dirty_price: np.ndarray,
        initial_ytm: Optional[np.ndarray] = None,
        tol: float = 1e-11,
        max_iter: int = 20,
    ) -> tuple[np.ndarray, int]:
        """Vectorized cubic-convergent Halley YTM solver with scalar Brent fallback."""
        n = cf_matrix.shape[0]
        if n == 0:
            return np.zeros((0,), dtype=np.float64), 0

        safe_w = np.where(valid_mask, weights_matrix, 0.0)
        safe_cf = np.where(valid_mask, cf_matrix, 0.0)
        has_cf = np.any(valid_mask, axis=1) & (target_dirty_price > 0.0)

        y0 = (
            initial_ytm.copy()
            if initial_ytm is not None
            else np.full(n, 0.07, dtype=np.float64)
        )
        # x = 1 + y / m > 0
        x = np.clip(1.0 + y0 / comp_freq, 0.05, 5.0)
        converged = ~has_cf

        for _ in range(max_iter):
            active = ~converged
            if not np.any(active):
                break
            x_act = x[active, None]
            w_act = safe_w[active]
            cf_act = safe_cf[active]

            inv_pow = np.power(x_act, -w_act)
            p_val = np.sum(cf_act * inv_pow, axis=1)
            f_val = p_val - target_dirty_price[active]

            done_now = np.abs(f_val) <= tol
            if np.all(done_now):
                converged[active] = True
                break

            inv_x = 1.0 / x_act[:, 0]
            pv_w = cf_act * inv_pow * w_act
            fp = -np.sum(pv_w, axis=1) * inv_x
            fpp = np.sum(pv_w * (w_act + 1.0), axis=1) * (inv_x * inv_x)

            denom = 2.0 * fp * fp - f_val * fpp
            safe_step = np.where(
                np.abs(denom) > 1e-24,
                (2.0 * f_val * fp) / np.where(np.abs(denom) > 1e-24, denom, 1.0),
                0.0,
            )
            x_new = np.clip(x[active] - safe_step, 0.05, 10.0)
            x[active] = np.where(done_now, x[active], x_new)
            conv_indices = np.flatnonzero(active)[done_now]
            converged[conv_indices] = True

        ytm = (x - 1.0) * comp_freq

        # Exact bracketed fallback for any non-converged lane
        fallback_indices = np.flatnonzero(~converged)
        fallback_count = int(fallback_indices.size)
        for idx in fallback_indices:
            m = float(comp_freq[idx])
            target = float(target_dirty_price[idx])
            m_mask = valid_mask[idx]
            cf_i = safe_cf[idx, m_mask]
            w_i = safe_w[idx, m_mask]

            def obj(y_val: float) -> float:
                b = 1.0 + y_val / m
                return float(np.sum(cf_i * np.power(b, -w_i))) - target

            lo = -0.85 * m
            hi = 5.0
            while obj(hi) > 0.0 and hi < 100.0:
                hi *= 2.0
            try:
                ytm[idx] = float(brentq(obj, lo, hi, xtol=1e-13, maxiter=100))
            except ValueError:
                ytm[idx] = 0.0

        ytm = np.where(has_cf, ytm, 0.0)
        return ytm, fallback_count

    @classmethod
    def evaluate_from_yields(
        cls,
        batch: VectorBatchInput,
        ytm: np.ndarray,
    ) -> VectorBatchOutput:
        """Compute dirty/clean prices and closed-form risk sensitivities from `ytm`."""
        n = batch.cf_matrix.shape[0]
        if n == 0:
            z = np.zeros((0,), dtype=np.float64)
            return VectorBatchOutput((), z, z, z, z, z, z, z, z, 0)

        dirty = cls.dirty_price_from_yield(
            batch.cf_matrix,
            batch.weights_matrix,
            batch.valid_mask,
            batch.comp_freq,
            ytm,
        )
        clean = dirty - batch.accrued_pct
        mac_dur, mod_dur, dv01, conv = cls._risk_metrics(batch, ytm, dirty)
        return VectorBatchOutput(
            instrument_ids=batch.instrument_ids,
            dirty_price_pct=dirty,
            clean_price_pct=clean,
            accrued_interest_pct=batch.accrued_pct,
            ytm=ytm,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            dv01_per_100=dv01,
            convexity=conv,
            fallback_count=0,
        )

    @classmethod
    def evaluate_from_discount_factors(
        cls,
        batch: VectorBatchInput,
        initial_ytm: Optional[np.ndarray] = None,
    ) -> VectorBatchOutput:
        """Price batch from `batch.df_matrix`, solve implied YTM, and compute risk."""
        n = batch.cf_matrix.shape[0]
        if n == 0:
            z = np.zeros((0,), dtype=np.float64)
            return VectorBatchOutput((), z, z, z, z, z, z, z, z, 0)

        dirty = cls.price_from_discount_factors(batch)
        clean = dirty - batch.accrued_pct
        ytm, fb_count = cls.solve_ytm_halley(
            batch.cf_matrix,
            batch.weights_matrix,
            batch.valid_mask,
            batch.comp_freq,
            dirty,
            initial_ytm=initial_ytm,
        )
        mac_dur, mod_dur, dv01, conv = cls._risk_metrics(batch, ytm, dirty)
        return VectorBatchOutput(
            instrument_ids=batch.instrument_ids,
            dirty_price_pct=dirty,
            clean_price_pct=clean,
            accrued_interest_pct=batch.accrued_pct,
            ytm=ytm,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            dv01_per_100=dv01,
            convexity=conv,
            fallback_count=fb_count,
        )

    @staticmethod
    def _risk_metrics(
        batch: VectorBatchInput,
        ytm: np.ndarray,
        dirty: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        base = (1.0 + ytm / batch.comp_freq)[:, None]
        safe_w = np.where(batch.valid_mask, batch.weights_matrix, 0.0)
        safe_cf = np.where(batch.valid_mask, batch.cf_matrix, 0.0)
        pvs = np.where(batch.valid_mask, safe_cf * np.power(base, -safe_w), 0.0)

        m = batch.comp_freq[:, None]
        t_years = safe_w / m
        weighted_t = np.sum(pvs * t_years, axis=1)
        second_sum = np.sum(pvs * safe_w * (safe_w + 1.0), axis=1)

        safe_dirty = np.where(dirty > 1e-12, dirty, 1.0)
        mac_dur = np.where(dirty > 1e-12, weighted_t / safe_dirty, 0.0)
        b1 = base[:, 0]
        mod_dur = mac_dur / b1
        dv01 = mod_dur * dirty * 1e-4
        m1 = batch.comp_freq
        conv = np.where(dirty > 1e-12, second_sum / (safe_dirty * m1 * m1 * b1 * b1), 0.0)
        return mac_dur, mod_dur, dv01, conv
