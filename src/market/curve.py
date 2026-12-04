"""Vectorized zero-coupon yield curves and credit spread term structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from scipy.interpolate import PchipInterpolator

from src.conventions.enums import CompoundingConvention, InterpolationMethod


def _rate_to_df(
    r: np.ndarray,
    t: np.ndarray,
    compounding: CompoundingConvention,
) -> np.ndarray:
    """Convert zero rate `r` at time `t` to discount factor."""
    t_safe = np.maximum(t, 0.0)
    if compounding == CompoundingConvention.CONTINUOUS:
        return np.exp(-r * t_safe)
    if compounding == CompoundingConvention.SIMPLE:
        return 1.0 / (1.0 + r * t_safe)
    freq_map = {
        CompoundingConvention.ANNUAL: 1.0,
        CompoundingConvention.SEMI_ANNUAL: 2.0,
        CompoundingConvention.QUARTERLY: 4.0,
        CompoundingConvention.MONTHLY: 12.0,
    }
    m = freq_map[compounding]
    return np.power(1.0 + r / m, -m * t_safe)


def _df_to_continuous_zero(df: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Convert discount factors to continuously compounded zero rates."""
    out = np.zeros_like(t, dtype=np.float64)
    mask = t > 1e-12
    out[mask] = -np.log(np.maximum(df[mask], 1e-18)) / t[mask]
    if not np.all(mask) and np.any(mask):
        first_pos = float(out[mask][0])
        out[~mask] = first_pos
    return out


class YieldCurve:
    """Deterministic, vectorized zero-rate and discount-factor curve."""

    def __init__(
        self,
        curve_id: str,
        tenors: Iterable[float],
        zero_rates: Iterable[float],
        compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS,
        interpolation: InterpolationMethod = InterpolationMethod.MONOTONE_CUBIC,
    ) -> None:
        t_arr = np.asarray(list(tenors), dtype=np.float64)
        r_arr = np.asarray(list(zero_rates), dtype=np.float64)
        if t_arr.ndim != 1 or r_arr.ndim != 1 or t_arr.size != r_arr.size or t_arr.size == 0:
            raise ValueError("tenors and zero_rates must be non-empty 1D arrays of equal length")
        if np.any(t_arr < 0.0):
            raise ValueError("Curve tenors must be non-negative")

        # Sort canonically for determinism
        order = np.argsort(t_arr, kind="mergesort")
        t_arr = t_arr[order]
        r_arr = r_arr[order]
        if np.any(np.diff(t_arr) <= 0.0):
            raise ValueError("Curve tenors must be strictly increasing")

        self.curve_id = curve_id
        self.compounding = compounding
        self.interpolation = interpolation
        self.tenors = t_arr
        self.input_rates = r_arr

        # Normalize internally to continuous zero rates and log discount factors
        dfs = _rate_to_df(r_arr, t_arr, compounding)
        self._dfs = dfs
        self._log_dfs = np.log(np.maximum(dfs, 1e-18))
        self._cont_zeros = _df_to_continuous_zero(dfs, t_arr)

        if self.tenors[0] > 0.0:
            self._interp_t = np.concatenate(([0.0], self.tenors))
            self._interp_r = np.concatenate(([self._cont_zeros[0]], self._cont_zeros))
            self._interp_log_df = np.concatenate(([0.0], self._log_dfs))
        else:
            self._interp_t = self.tenors
            self._interp_r = self._cont_zeros
            self._interp_log_df = self._log_dfs

        self._pchip_r: Optional[PchipInterpolator] = None
        if self.interpolation == InterpolationMethod.MONOTONE_CUBIC and self._interp_t.size >= 2:
            self._pchip_r = PchipInterpolator(self._interp_t, self._interp_r, extrapolate=False)

    def continuous_zero_rates(self, t: np.ndarray | float) -> np.ndarray:
        """Evaluate continuously compounded zero rates at tenor(s) `t` (flat extrapolation)."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = t_arr.ndim == 0
        t_vec = np.atleast_1d(t_arr)
        t_clamped = np.clip(t_vec, self._interp_t[0], self._interp_t[-1])

        if self.interpolation == InterpolationMethod.MONOTONE_CUBIC and self._pchip_r is not None:
            rates = self._pchip_r(t_clamped)
        elif self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            log_dfs = np.interp(t_clamped, self._interp_t, self._interp_log_df)
            rates = np.where(t_clamped > 1e-12, -log_dfs / np.maximum(t_clamped, 1e-12), self._interp_r[0])
        else:
            rates = np.interp(t_clamped, self._interp_t, self._interp_r)

        return float(rates[0]) if scalar else rates  # type: ignore[return-value]

    def discount_factors(self, t: np.ndarray | float) -> np.ndarray:
        """Evaluate discount factors `DF(t)` deterministically."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = t_arr.ndim == 0
        t_vec = np.maximum(np.atleast_1d(t_arr), 0.0)

        if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            t_clamped = np.clip(t_vec, self._interp_t[0], self._interp_t[-1])
            log_dfs = np.interp(t_clamped, self._interp_t, self._interp_log_df)
            # Flat zero-rate extrapolation beyond last tenor
            beyond = t_vec > self._interp_t[-1]
            if np.any(beyond):
                log_dfs = np.where(beyond, -self._interp_r[-1] * t_vec, log_dfs)
            dfs = np.where(t_vec <= 1e-12, 1.0, np.exp(log_dfs))
        else:
            r = np.atleast_1d(self.continuous_zero_rates(t_vec))
            dfs = np.where(t_vec <= 1e-12, 1.0, np.exp(-r * t_vec))

        return float(dfs[0]) if scalar else dfs  # type: ignore[return-value]

    def forward_rates(
        self,
        t1: np.ndarray | float,
        t2: np.ndarray | float,
        compounding: CompoundingConvention = CompoundingConvention.SIMPLE,
    ) -> np.ndarray | float:
        """Compute forward rate between `t1` and `t2`."""
        t1_arr = np.asarray(t1, dtype=np.float64)
        t2_arr = np.asarray(t2, dtype=np.float64)
        scalar = t1_arr.ndim == 0 and t2_arr.ndim == 0
        dt = np.maximum(t2_arr - t1_arr, 1e-9)
        df1 = np.atleast_1d(self.discount_factors(t1_arr))
        df2 = np.atleast_1d(self.discount_factors(t2_arr))
        ratio = df1 / np.maximum(df2, 1e-18)
        if compounding == CompoundingConvention.CONTINUOUS:
            fwd = np.log(ratio) / dt
        else:
            fwd = (ratio - 1.0) / dt
        return float(fwd[0]) if scalar else fwd

    def shifted(
        self,
        parallel_bps: float = 0.0,
        key_rate_tenor: Optional[float] = None,
        key_rate_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0),
    ) -> "YieldCurve":
        """Return a shifted copy of the curve (parallel or tent-shaped key-rate bump)."""
        shift = parallel_bps / 10_000.0
        if key_rate_tenor is None:
            new_cont = self._cont_zeros + shift
            return YieldCurve(
                curve_id=f"{self.curve_id}_shift_{parallel_bps:+.2f}bp",
                tenors=self.tenors,
                zero_rates=new_cont,
                compounding=CompoundingConvention.CONTINUOUS,
                interpolation=self.interpolation,
            )

        # Build triangular tent bump over sorted key-rate grid
        grid = sorted(key_rate_grid)
        idx = grid.index(key_rate_tenor)
        left = grid[idx - 1] if idx > 0 else 0.0
        right = grid[idx + 1] if idx + 1 < len(grid) else float("inf")
        eval_tenors = np.unique(np.concatenate((self.tenors, np.asarray(grid, dtype=np.float64))))
        base_r = np.atleast_1d(self.continuous_zero_rates(eval_tenors))
        weights = np.zeros_like(eval_tenors)
        for i, t_val in enumerate(eval_tenors):
            if np.isclose(t_val, key_rate_tenor):
                weights[i] = 1.0
            elif left < t_val < key_rate_tenor:
                weights[i] = (t_val - left) / (key_rate_tenor - left)
            elif key_rate_tenor < t_val < right:
                weights[i] = 1.0 if np.isinf(right) else (right - t_val) / (right - key_rate_tenor)
            elif idx == len(grid) - 1 and t_val > key_rate_tenor:
                weights[i] = 1.0
            elif idx == 0 and t_val < key_rate_tenor:
                weights[i] = 1.0

        return YieldCurve(
            curve_id=f"{self.curve_id}_krd_{key_rate_tenor}y_{parallel_bps:+.2f}bp",
            tenors=eval_tenors,
            zero_rates=base_r + shift * weights,
            compounding=CompoundingConvention.CONTINUOUS,
            interpolation=self.interpolation,
        )


@dataclass(frozen=True, slots=True)
class CreditSpreadCurve:
    """Term structure of credit spreads in decimal yield units."""

    spread_id: str
    tenors: np.ndarray
    spreads_decimal: np.ndarray

    @classmethod
    def from_bps_dict(cls, spread_id: str, nodes_bps: dict[float, float]) -> "CreditSpreadCurve":
        if not nodes_bps:
            return cls(
                spread_id=spread_id,
                tenors=np.array([1.0], dtype=np.float64),
                spreads_decimal=np.array([0.0], dtype=np.float64),
            )
        items = sorted(nodes_bps.items(), key=lambda kv: kv[0])
        tenors = np.asarray([k for k, _ in items], dtype=np.float64)
        spreads = np.asarray([v / 10_000.0 for _, v in items], dtype=np.float64)
        return cls(spread_id=spread_id, tenors=tenors, spreads_decimal=spreads)

    def spread_at(self, t: np.ndarray | float) -> np.ndarray | float:
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = t_arr.ndim == 0
        val = np.interp(np.atleast_1d(t_arr), self.tenors, self.spreads_decimal)
        return float(val[0]) if scalar else val
