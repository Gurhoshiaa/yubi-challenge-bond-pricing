"""Orchestrated deterministic bond pricing engine combining vectorized DCF,
short-rate lattice option pricing, Z-spread/OAS, and key-rate durations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from src.conventions.calendar import HolidayCalendar
from src.conventions.daycount import year_fraction
from src.conventions.enums import BondStructure, CouponFrequency, DayCountConvention
from src.instruments.schedule import CashFlowSchedule, generate_schedule
from src.instruments.term_sheet import BondTermSheet
from src.market.curve import CreditSpreadCurve, YieldCurve
from src.market.snapshot import MarketDataSnapshot
from src.pricing.lattice import LatticeOptionResult, price_callable_puttable_lattice
from src.pricing.vector_kernel import VectorBatchInput, VectorPricingKernel, pack_batch_inputs


@dataclass(frozen=True, slots=True)
class BondValuationResult:
    """Complete valuation, yield, spread, and risk output for a single bond."""

    instrument_id: str
    structure: str
    settlement_date: date
    currency: str
    face_value: float
    clean_price_pct: float
    dirty_price_pct: float
    accrued_interest_pct: float
    market_value_notional: float
    ytm: float
    ytw: float
    macaulay_duration: float
    modified_duration: float
    dv01_per_100: float
    convexity: float
    z_spread_bps: Optional[float] = None
    oas_bps: Optional[float] = None
    embedded_option_value_pct: Optional[float] = None
    effective_duration: Optional[float] = None
    effective_convexity: Optional[float] = None
    key_rate_durations: dict[float, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PortfolioValuationSummary:
    """Batch valuation summary with deterministic portfolio aggregates."""

    snapshot_id: str
    valuation_date: date
    bond_count: int
    total_notional: float
    total_market_value: float
    weighted_ytm: float
    weighted_modified_duration: float
    total_dv01: float
    halley_fallback_count: int
    results: tuple[BondValuationResult, ...]


class BondPricingEngine:
    """High-throughput deterministic fixed-income pricing engine."""

    def __init__(
        self,
        key_rate_tenors: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 30.0),
        lattice_steps: int = 64,
    ) -> None:
        self.key_rate_tenors = key_rate_tenors
        self.lattice_steps = lattice_steps

    def _build_schedule_with_forwards(
        self,
        ts: BondTermSheet,
        snapshot: MarketDataSnapshot,
        cal: HolidayCalendar,
        curve: YieldCurve,
    ) -> CashFlowSchedule:
        if ts.structure != BondStructure.FLOATING_RATE:
            return generate_schedule(ts, calendar=cal)

        # Project forward rates deterministically from curve + benchmark fixing for active period
        base_sched = generate_schedule(ts, calendar=cal)
        val_date = snapshot.valuation_date
        settle = cal.add_business_days(val_date, ts.settlement_lag_days)
        fixing = (
            snapshot.benchmark_fixings.get(ts.benchmark_index)
            if ts.benchmark_index
            else None
        )
        fwd_rates: list[float] = []
        for p in base_sched.periods:
            if p.accrual_start <= settle < p.accrual_end and fixing is not None:
                fwd_rates.append(fixing)
            elif p.accrual_end <= val_date:
                fwd_rates.append(fixing if fixing is not None else ts.coupon_rate)
            else:
                t1 = max(0.0, (p.accrual_start.toordinal() - val_date.toordinal()) / 365.0)
                t2 = max(t1 + 1e-4, (p.accrual_end.toordinal() - val_date.toordinal()) / 365.0)
                fwd_rates.append(float(curve.forward_rates(t1, t2)))
        return generate_schedule(ts, calendar=cal, forward_rates=fwd_rates)

    def _compute_discount_matrix(
        self,
        batch: VectorBatchInput,
        term_sheets: list[BondTermSheet],
        settlement_dates: list[date],
        snapshot: MarketDataSnapshot,
        curves: dict[str, YieldCurve],
    ) -> np.ndarray:
        """Compute credit-adjusted discount factors from `settlement_date` to each CF."""
        n, m = batch.cf_matrix.shape
        if n == 0 or m == 0:
            return np.zeros((n, m), dtype=np.float64)

        df_mat = np.ones((n, m), dtype=np.float64)
        val_ord = snapshot.valuation_date.toordinal()

        # Group by curve_id so curve interpolation runs in vectorized chunks
        curve_groups: dict[str, list[int]] = {}
        credit_curves: list[CreditSpreadCurve] = []
        t_settle_arr = np.zeros(n, dtype=np.float64)

        for i, (ts, settle) in enumerate(zip(term_sheets, settlement_dates)):
            cid = ts.spread_curve_id if ts.spread_curve_id in curves else snapshot.default_curve_id
            curve_groups.setdefault(cid, []).append(i)
            credit_curves.append(
                snapshot.build_credit_curve(ts.spread_curve_id, ts.credit_rating)
            )
            t_settle_arr[i] = max(0.0, (settle.toordinal() - val_ord) / 365.0)

        for cid, row_indices in curve_groups.items():
            curve = curves.get(cid) or curves[snapshot.default_curve_id]
            idx_arr = np.asarray(row_indices, dtype=np.int64)
            t_sub = batch.t_curve_matrix[idx_arr]
            df_rf = np.atleast_2d(curve.discount_factors(t_sub))
            df_rf_settle = np.atleast_1d(curve.discount_factors(t_settle_arr[idx_arr]))[:, None]

            spread_mat = np.zeros_like(t_sub)
            spread_settle = np.zeros((idx_arr.size, 1), dtype=np.float64)
            for local_r, global_i in enumerate(row_indices):
                cc = credit_curves[global_i]
                spread_mat[local_r] = cc.spread_at(t_sub[local_r])
                spread_settle[local_r, 0] = float(cc.spread_at(t_settle_arr[global_i]))

            dt_from_settle = np.maximum(t_sub - t_settle_arr[idx_arr, None], 0.0)
            df_credit = (df_rf / np.maximum(df_rf_settle, 1e-18)) * np.exp(
                -(spread_mat * t_sub - spread_settle * t_settle_arr[idx_arr, None])
            )
            # Zero out masked entries cleanly
            df_mat[idx_arr] = np.where(batch.valid_mask[idx_arr], df_credit, 0.0)
            _ = dt_from_settle  # keeps intent explicit

        return df_mat

    def _solve_z_spread_bps(
        self,
        cfs: np.ndarray,
        t_curve: np.ndarray,
        t_settle: float,
        curve: YieldCurve,
        target_dirty_pct: float,
    ) -> float:
        """Solve constant continuous Z-spread (bps) over `curve` matching `target_dirty_pct`."""
        if cfs.size == 0 or target_dirty_pct <= 0.0:
            return 0.0
        df_rf = np.atleast_1d(curve.discount_factors(t_curve))
        df_rf_s = max(float(curve.discount_factors(t_settle)), 1e-18)
        dt = np.maximum(t_curve - t_settle, 0.0)
        base_ratio = df_rf / df_rf_s

        def obj(z: float) -> float:
            return float(np.sum(cfs * base_ratio * np.exp(-z * dt))) - target_dirty_pct

        try:
            z_val = float(brentq(obj, -0.25, 2.0, xtol=1e-11, maxiter=80))
            return z_val * 10_000.0
        except ValueError:
            return 0.0

    def _compute_ytw(
        self,
        ts: BondTermSheet,
        sched: CashFlowSchedule,
        settle: date,
        cal: HolidayCalendar,
        target_dirty_pct: float,
        ytm: float,
    ) -> float:
        """Compute Yield-to-Worst across maturity and all embedded call/put dates."""
        if not ts.embedded_options:
            return ytm

        worst_y = ytm
        freq = max(int(ts.frequency), 1)
        scale = 100.0 / ts.face_value

        for opt in ts.embedded_options:
            if opt.exercise_date <= settle or opt.exercise_date >= ts.maturity_date:
                continue
            cfs: list[float] = []
            weights: list[float] = []
            cum_w = 0.0
            active_p = sched.find_accrual_period(settle)
            for p in sched.periods:
                if p.payment_date <= settle:
                    continue
                if p.accrual_start >= opt.exercise_date:
                    break
                is_ex = (
                    active_p is not None
                    and p.period_index == active_p.period_index
                    and sched.is_ex_dividend(settle, p)
                )
                if p.accrual_end >= opt.exercise_date:
                    # Truncate final period at exercise date with strike + accrued
                    ex_acc = float(
                        sched.accrued_interest(opt.exercise_date, ts, calendar=cal)
                    ) * scale
                    rem_dcf = year_fraction(
                        max(settle, p.accrual_start),
                        opt.exercise_date,
                        ts.day_count,
                        ref_start=p.ref_start,
                        ref_end=p.ref_end,
                        frequency=freq,
                        calendar=cal,
                    )
                    cum_w += rem_dcf * freq
                    cfs.append(opt.strike_price + ex_acc)
                    weights.append(cum_w)
                    break
                cf_pct = (p.principal_payment if is_ex else p.coupon_payment + p.principal_payment) * scale
                if p.accrual_start <= settle < p.accrual_end:
                    rem_dcf = year_fraction(
                        settle, p.accrual_end, ts.day_count, ref_start=p.ref_start, ref_end=p.ref_end, frequency=freq, calendar=cal
                    )
                    cum_w += rem_dcf * freq
                else:
                    cum_w += p.day_count_fraction * freq
                cfs.append(cf_pct)
                weights.append(cum_w)

            if cfs:
                y_ex, _ = VectorPricingKernel.solve_ytm_halley(
                    np.asarray([cfs], dtype=np.float64),
                    np.asarray([weights], dtype=np.float64),
                    np.ones((1, len(cfs)), dtype=bool),
                    np.asarray([float(freq)], dtype=np.float64),
                    np.asarray([target_dirty_pct], dtype=np.float64),
                    initial_ytm=np.asarray([ytm], dtype=np.float64),
                )
                if opt.option_type == "CALL":
                    worst_y = min(worst_y, float(y_ex[0]))
                else:
                    worst_y = max(worst_y, float(y_ex[0]))
        return worst_y

    def price_portfolio(
        self,
        term_sheets: list[BondTermSheet],
        snapshot: MarketDataSnapshot,
        compute_krd: bool = False,
        compute_z_spread: bool = True,
    ) -> PortfolioValuationSummary:
        """Price a heterogeneous batch of bonds deterministically."""
        if not term_sheets:
            return PortfolioValuationSummary(
                snapshot_id=snapshot.snapshot_id,
                valuation_date=snapshot.valuation_date,
                bond_count=0,
                total_notional=0.0,
                total_market_value=0.0,
                weighted_ytm=0.0,
                weighted_modified_duration=0.0,
                total_dv01=0.0,
                halley_fallback_count=0,
                results=(),
            )

        curves = snapshot.build_yield_curves()
        default_curve = curves[snapshot.default_curve_id]
        items: list[tuple[BondTermSheet, CashFlowSchedule, Optional[HolidayCalendar]]] = []
        settlement_dates: list[date] = []

        for ts in term_sheets:
            cal = snapshot.get_calendar(ts.calendar)
            settle = cal.add_business_days(snapshot.valuation_date, ts.settlement_lag_days)
            curve = curves.get(ts.spread_curve_id or "", default_curve)
            sched = self._build_schedule_with_forwards(ts, snapshot, cal, curve)
            items.append((ts, sched, cal))
            settlement_dates.append(settle)

        raw_batch = pack_batch_inputs(items, settlement_dates, snapshot.valuation_date)
        df_mat = self._compute_discount_matrix(
            raw_batch, term_sheets, settlement_dates, snapshot, curves
        )
        batch = VectorBatchInput(
            instrument_ids=raw_batch.instrument_ids,
            cf_matrix=raw_batch.cf_matrix,
            weights_matrix=raw_batch.weights_matrix,
            t_curve_matrix=raw_batch.t_curve_matrix,
            valid_mask=raw_batch.valid_mask,
            comp_freq=raw_batch.comp_freq,
            accrued_pct=raw_batch.accrued_pct,
            df_matrix=df_mat,
        )
        vec_out = VectorPricingKernel.evaluate_from_discount_factors(batch)

        # Optional Key-Rate Durations via vectorized curve bumps
        krd_maps: list[dict[float, float]] = [{} for _ in term_sheets]
        if compute_krd:
            bump_bps = 5.0
            dy = bump_bps / 10_000.0
            for kr_tenor in self.key_rate_tenors:
                bumped_up = {
                    cid: c.shifted(parallel_bps=bump_bps, key_rate_tenor=kr_tenor, key_rate_grid=self.key_rate_tenors)
                    for cid, c in curves.items()
                }
                bumped_dn = {
                    cid: c.shifted(parallel_bps=-bump_bps, key_rate_tenor=kr_tenor, key_rate_grid=self.key_rate_tenors)
                    for cid, c in curves.items()
                }
                df_up = self._compute_discount_matrix(
                    raw_batch, term_sheets, settlement_dates, snapshot, bumped_up
                )
                df_dn = self._compute_discount_matrix(
                    raw_batch, term_sheets, settlement_dates, snapshot, bumped_dn
                )
                p_up = np.sum(np.where(batch.valid_mask, batch.cf_matrix * df_up, 0.0), axis=1)
                p_dn = np.sum(np.where(batch.valid_mask, batch.cf_matrix * df_dn, 0.0), axis=1)
                p_0 = vec_out.dirty_price_pct
                krds = np.where(p_0 > 1e-12, (p_dn - p_up) / (2.0 * p_0 * dy), 0.0)
                for i in range(len(term_sheets)):
                    krd_maps[i][kr_tenor] = float(krds[i])

        results: list[BondValuationResult] = []
        val_ord = snapshot.valuation_date.toordinal()
        total_notional = 0.0
        total_mv = 0.0
        weighted_ytm_num = 0.0
        weighted_dur_num = 0.0
        total_dv01 = 0.0

        for i, ((ts, sched, cal), settle) in enumerate(zip(items, settlement_dates)):
            dirty_pct = float(vec_out.dirty_price_pct[i])
            clean_pct = float(vec_out.clean_price_pct[i])
            acc_pct = float(vec_out.accrued_interest_pct[i])
            ytm = float(vec_out.ytm[i])
            mac_dur = float(vec_out.macaulay_duration[i])
            mod_dur = float(vec_out.modified_duration[i])
            dv01_100 = float(vec_out.dv01_per_100[i])
            conv = float(vec_out.convexity[i])

            emb_opt_val: Optional[float] = None
            eff_dur: Optional[float] = None
            eff_conv: Optional[float] = None
            oas_bps: Optional[float] = None

            mkt_clean = snapshot.market_clean_prices.get(ts.instrument_id)
            mkt_dirty = (mkt_clean + acc_pct) if mkt_clean is not None else None

            if ts.embedded_options:
                base_c = curves.get(ts.spread_curve_id or "", default_curve)
                cc = snapshot.build_credit_curve(ts.spread_curve_id, ts.credit_rating)
                lat: LatticeOptionResult = price_callable_puttable_lattice(
                    ts,
                    sched,
                    settle,
                    snapshot.valuation_date,
                    base_c,
                    cc,
                    short_rate_vol_bps=snapshot.short_rate_vol_bps,
                    calendar=cal,
                    n_steps=self.lattice_steps,
                    market_dirty_price_pct=mkt_dirty,
                )
                dirty_pct = lat.option_adjusted_dirty_pct
                clean_pct = lat.option_adjusted_clean_pct
                emb_opt_val = lat.embedded_option_value_pct
                eff_dur = lat.effective_duration
                eff_conv = lat.effective_convexity
                oas_bps = lat.oas_bps
                # Re-solve YTM to match option-adjusted dirty price
                ytm_arr, _ = VectorPricingKernel.solve_ytm_halley(
                    batch.cf_matrix[i : i + 1],
                    batch.weights_matrix[i : i + 1],
                    batch.valid_mask[i : i + 1],
                    batch.comp_freq[i : i + 1],
                    np.asarray([dirty_pct], dtype=np.float64),
                    initial_ytm=np.asarray([ytm], dtype=np.float64),
                )
                ytm = float(ytm_arr[0])

            ytw = self._compute_ytw(ts, sched, settle, cal, dirty_pct, ytm)

            z_spread: Optional[float] = None
            if compute_z_spread:
                target_for_z = mkt_dirty if mkt_dirty is not None else dirty_pct
                mask_i = batch.valid_mask[i]
                base_c = curves.get(ts.spread_curve_id or "", default_curve)
                z_spread = self._solve_z_spread_bps(
                    batch.cf_matrix[i, mask_i],
                    batch.t_curve_matrix[i, mask_i],
                    max(0.0, (settle.toordinal() - val_ord) / 365.0),
                    base_c,
                    target_for_z,
                )

            mv = (dirty_pct / 100.0) * ts.face_value
            dv01_notional = (dv01_100 / 100.0) * ts.face_value

            total_notional += ts.face_value
            total_mv += mv
            weighted_ytm_num += ytm * mv
            weighted_dur_num += (eff_dur if eff_dur is not None else mod_dur) * mv
            total_dv01 += dv01_notional

            results.append(
                BondValuationResult(
                    instrument_id=ts.instrument_id,
                    structure=ts.structure.value,
                    settlement_date=settle,
                    currency=ts.currency,
                    face_value=ts.face_value,
                    clean_price_pct=clean_pct,
                    dirty_price_pct=dirty_pct,
                    accrued_interest_pct=acc_pct,
                    market_value_notional=mv,
                    ytm=ytm,
                    ytw=ytw,
                    macaulay_duration=mac_dur,
                    modified_duration=mod_dur,
                    dv01_per_100=dv01_100,
                    convexity=conv,
                    z_spread_bps=z_spread,
                    oas_bps=oas_bps,
                    embedded_option_value_pct=emb_opt_val,
                    effective_duration=eff_dur,
                    effective_convexity=eff_conv,
                    key_rate_durations=krd_maps[i],
                )
            )

        w_ytm = weighted_ytm_num / total_mv if total_mv > 0.0 else 0.0
        w_dur = weighted_dur_num / total_mv if total_mv > 0.0 else 0.0
        return PortfolioValuationSummary(
            snapshot_id=snapshot.snapshot_id,
            valuation_date=snapshot.valuation_date,
            bond_count=len(results),
            total_notional=total_notional,
            total_market_value=total_mv,
            weighted_ytm=w_ytm,
            weighted_modified_duration=w_dur,
            total_dv01=total_dv01,
            halley_fallback_count=vec_out.fallback_count,
            results=tuple(results),
        )
