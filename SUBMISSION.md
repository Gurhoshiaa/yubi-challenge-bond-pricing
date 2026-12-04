**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Gurhoshiaa  
**Institution & Roll Identifier:** 23BPS1006  
**GitHub Repository Link:** https://github.com/Gurhoshiaa/yubi-challenge-bond-pricing  
**Target Commit Hash:** e76b0380d339646128076688c778b9ae26b4c12e

## 1. Problem Definition
Institutional fixed-income platforms require a deterministic, high-throughput pricing engine uniting legal term-sheet conventions with portfolio risk analytics and market demand clearing. Naive engines break on ICMA quasi-coupon stubs, ex-dividend negative accrued interest, amortizing schedules, embedded options, and nonlinear demand elasticity, or trade accuracy for speed. Our engine achieves bit-exact determinism, 34-digit `Decimal` parity (`< 2.2e-12`), and >110,000 bonds/sec vectorized throughput.

## 2. Solution Approach with Usecase
User workflow runs in five deterministic steps:
1. **Ingest Snapshot**: Validate `MarketDataSnapshot` (zero/spread curves, fixings, custom holidays, market prices), `BondTermSheet`s, and `DemandScheduleSpec`s.
2. **Build Schedules**: Resolve calendars, stubs, EOM, step-ups, amortizations, FRN forwards, and ex-dividend windows.
3. **Price & Invert Yields**: Discount cash flows, solve YTM via Halley iteration, and compute duration, convexity, DV01, Z-spread, YTW, and KRD.
4. **Price Options**: Value callable/puttable bonds on a calibrated Normal short-rate tree with OAS.
5. **Solve Clearing**: Couple fair price with isoelastic, logistic, or order-book demand curves for clearing price, yield concession, and elasticity.

**Trade-Off Rationale:** A dual-kernel design (34-digit `Decimal` oracle + vectorized NumPy SoA kernel) avoids pure `Decimal` bottlenecks while verifying `float64` parity.

## 3. User Interface Design
The Typer + Rich CLI (`src/cli.py`) prints valuation and demand-clearing tables (clean/dirty/accrued %, YTM, YTW, duration, Z-spread, OAS, clearing price, bps concession, bid-to-cover), parity error, SHA-256 digest, and exports canonical sorted JSON (`output/evaluation_report.json`).

## 4. System Architecture & Technical Approach
- **Calendars & Day-Counts (`src/conventions/`)**: Weekday counts use $O(1)$ ordinal arithmetic with $O(\log H)$ `bisect` holiday filtering. `ACT/ACT_ICMA` splits irregular stubs into notional quasi-coupon periods per ICMA Rule 251.
- **Curves (`src/market/curve.py`)**: `PchipInterpolator` monotone cubic splines prevent forward-rate oscillation; triangular tent shifts yield Key-Rate Durations.
- **Pricing Kernels (`src/pricing/`)**: Ragged schedules pack into contiguous $(N, M)$ `float64` arrays. YTM solves $\sum CF_j(1+y/m)^{-w_j}=P$ via cubic Halley iteration with `brentq` fallback (0 fallbacks across 25,000 bonds). Callable/puttable bonds use a closed-form Normal tree calibrated to cumulative discount factors.
- **Demand Elasticity (`src/demand/elasticity.py`)**: Evaluates `ISOELASTIC`, `LOGISTIC_BOOK`, and piecewise-linear `ORDER_BOOK` schedules, solving $Q(P^*)=Q_{\text{target}}$ and exact clearing YTM.

## 5. Invariants, Concurrency & Edge Conditions
Verified across 37 automated tests:
- **Clean/Dirty**: $|(P_{\text{clean}}+AI)-P_{\text{dirty}}|<10^{-11}$.
- **Par & Zero-Coupon**: Regular $y=c$ bonds price to `100.000000000000`.
- **Parity & Round-Trip**: Decimal vs. Vector difference `< 1e-9` across 200 out-of-sample bonds; YTM round-trip `< 1e-10`.
- **Option Dominance**: $P_{\text{callable}} \le P_{\text{bullet}} \le P_{\text{puttable}}$; $\text{YTW}_{\text{callable}} \le \text{YTM}_{\text{callable}}$.
- **Demand Monotonicity**: $\partial Q/\partial P \le 0$ and exact clearing $Q(P^*)=Q_{\text{target}}$.
- **Edge Cases**: Ex-dividend negative accrued boundaries, leap-year splits, 2-day/50-year maturities, negative yields (`-0.75%`), step-ups, FRN caps/floors, and invalid term-sheet rejection. Single-threaded BLAS (`OMP_NUM_THREADS=1`) ensures bit-identical SHA-256 outputs.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Windows 11, Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, single-threaded (`PYTHONHASHSEED=0`).
- **Sample (10 instruments)**: Decimal-vs-Vector max error = `2.117e-12` per 100 face; `0` fallbacks.
- **10,000 Bonds**: E2E = `1,778.9 ms` (`5,622 bonds/s`); Kernel p50 = `89.60 ms`, p95 = `92.84 ms`, p99 = `93.86 ms` (`111,385 bonds/s`).
- **25,000 Bonds**: E2E = `4,507.97 ms` (`5,546 bonds/s`); Kernel p50 = `211.37 ms`, p95 = `224.59 ms`, p99 = `228.93 ms` (`117,207 bonds/s`), `0` fallbacks.
- **Tests**: `37/37` passing in `3.23 s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Padding vs. CSR**: Dense $(N, M)$ arrays waste memory when 30Y monthly bonds ($M=360$) mix with 1Y zeros ($M=1$).
- **10× Bottleneck & Fix**: At 250k+ bonds, Python schedule generation (~95% of E2E runtime) dominates. Remediate by bucketing schedules by maturity/frequency and compiling `generate_schedule` + SoA packing in Rust/PyO3 while retaining the `Decimal` oracle.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used**: Gemini AI engineering assistant for modular scaffolding, tests, and verification.
- **Flawed Logic Diagnosed & Fixed**: Initial tree calibration (`src/pricing/lattice.py`) matched Arrow-Debreu sums $\sum_j Q_{i,j} e^{-r_{i,j}dt}$ to 1-step forward discount factors $P(t_i, t_{i+1})$ instead of cumulative $P(0, t_{i+1})$, and treated `short_rate_vol_bps = 85.0` as lognormal vol. Tree drift collapsed to `1e-6`, mispricing `IN_CALLABLE_2032` at `~118%`. Caught via dominance checks and fixed using closed-form cumulative-DF Normal calibration (`alpha_i` exact to `1e-16`), restoring `IN_CALLABLE_2032` to `100.5106%` (`0.9496%` option value, `27.29 bps` OAS).
