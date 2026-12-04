# High-Precision Bond Pricing Engine (Yubi Engineering Challenge — Problem 1)

A deterministic, high-throughput fixed-income valuation, risk analytics, and demand-clearing pricing engine supporting complex bond term sheets, ISDA/ICMA/FIMMDA day-count conventions, business-day calendars, short-rate lattice option pricing, and price elasticity of demand.

---

## One-Command Execution

Run end-to-end evaluation (10 heterogeneous Indian/global bonds, Decimal-vs-Vector parity audit, demand-clearing elasticity, SHA-256 determinism digest, and 10,000-bond throughput benchmark):

```bash
python -m src.cli run --input data/sample_evaluation.json --benchmark-count 10000
```

Or via `make` / Docker:

```bash
make run          # Runs end-to-end evaluation + 10k benchmark
make test         # Runs full unit, edge-case, and invariant test suite
make docker-run   # Builds pinned container, runs pytest, executes end-to-end CLI
```

---

## Repository Architecture

```text
yubi-challenge-bond-pricing/
├── README.md
├── SUBMISSION.md                  # Concise <=800-word technical defense write-up
├── Dockerfile                     # Pinned Python 3.14-slim reproducible image
├── pyproject.toml                 # Pinned project metadata & pytest config
├── requirements.txt               # Exact == pinned dependencies
├── Makefile                       # Single-command execution routines
├── data/
│   └── sample_evaluation.json     # Multi-convention bond & demand evaluation bundle
├── src/
│   ├── conventions/
│   │   ├── enums.py               # DayCount, BusinessDay, Frequency, Stub, Structure
│   │   ├── calendar.py            # O(log H) ordinal calendars & rolling conventions
│   │   └── daycount.py            # 34-digit Decimal, float64, & vectorized day-counts
│   ├── instruments/
│   │   ├── term_sheet.py          # Validated immutable Pydantic term sheets
│   │   └── schedule.py            # Stub, EOM, ex-div, amortizing, step-up, FRN schedules
│   ├── market/
│   │   ├── curve.py               # Monotone cubic/log-DF zero curves & credit spreads
│   │   └── snapshot.py            # Immutable MarketDataSnapshot contract
│   ├── pricing/
│   │   ├── decimal_kernel.py      # 34-digit Decimal reference valuation & YTM solver
│   │   ├── vector_kernel.py       # SoA NumPy kernel + damped Halley YTM solver
│   │   ├── lattice.py             # Closed-form calibrated Normal tree (Callable/Puttable/OAS)
│   │   └── engine.py              # Orchestrated portfolio valuation, KRD, Z-spread, YTW
│   ├── demand/
│   │   └── elasticity.py          # Isoelastic, logistic, & order-book clearing solver
│   ├── io.py                      # Canonical orjson serialization & SHA-256 digest
│   ├── benchmark.py               # Latency percentile (p50/p95/p99) & throughput harness
│   └── cli.py                     # Typer + Rich CLI entrypoint
└── tests/
    ├── test_daycount_and_calendar.py
    ├── test_schedule_conventions.py
    ├── test_pricing_invariants.py
    ├── test_demand_elasticity.py
    └── test_determinism_and_stress.py
```

---

## Execution Flow

```mermaid
flowchart LR
    A["MarketDataSnapshot + TermSheets + DemandSpecs"] --> B["Calendar & Schedule Generator"]
    B --> C["SoA Matrix Packer (N x M)"]
    C --> D["Vectorized DCF + Halley YTM Kernel"]
    B --> E["34-digit Decimal Audit Kernel"]
    B --> F["Calibrated Normal Lattice (Callable/Puttable/OAS)"]
    D --> G["Risk & Spreads (ModDur, DV01, Convexity, KRD, Z-Spread)"]
    G --> H["Demand Elasticity & Clearing Solver"]
    E --> I["Canonical JSON + SHA-256 Digest"]
    H --> I
```

---

## Supported Conventions & Capabilities

- **Day-Count Fractions**: `ACT/365F`, `ACT/360`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` (including long/short quasi-coupon stubs), `30/360_US`, `30E/360`, `30E/360_ISDA`, `BUS/252`.
- **Calendars & Rolling**: `IN_MUMBAI`, `TARGET`, `US_NYSE`, `UK_LON`, `WEEKEND_ONLY` + runtime custom holiday injection; `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`, `UNADJUSTED`.
- **Complex Term Sheets**: Fixed Bullet, Zero-Coupon, Amortizing (custom & equal), Step-Up/Step-Down, Floating-Rate Notes (forward projection + caps/floors/leverage), Callable/Puttable (`YTC`, `YTP`, `YTW`, `OAS`, Effective Duration/Convexity), ex-dividend negative accrued windows, and EOM preservation.
- **Price Elasticity of Demand**: `ISOELASTIC`, `LOGISTIC_BOOK`, and empirical `ORDER_BOOK` cumulative bid schedules solving clearing clean price, clearing YTM, yield concession (bps), bid-to-cover ratio, point/arc elasticity, and yield semi-elasticity.
