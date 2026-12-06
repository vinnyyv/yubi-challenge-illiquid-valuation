# Illiquid Fixed-Income Valuation & Conformal Uncertainty Engine

An end-to-end inference engine for valuing thinly traded corporate bonds and quantifying pricing uncertainty with finite-sample coverage guarantees. Built for the **Yubi Engineering Campus Challenge (Problem 2: Illiquid Asset Valuation & Uncertainty Calibration)**.

---

## Overview

Corporate bond markets are inherently sparse: many live issues trade infrequently or not at all over multi-month horizons. Point estimates alone are insufficient for risk, mark-to-market, or collateral workflows when observation density varies across orders of magnitude.

This system produces:
1. **Point Valuations** — G-spread (in basis points), clean price, dirty price, accrued interest, and yield-to-maturity (YTM) for every live bond, including un-traded bonds and ad-hoc term sheets.
2. **Calibrated Prediction Intervals** — 80%, 90%, and 95% spread and price intervals (configurable) using **Mondrian Conformalized Quantile Regression (CQR)** partitioned by liquidity bucket, plus online **Adaptive Conformal Inference (ACI)** for non-stationary regimes.
3. **Auditability & Explainability** — Per-bond SHAP-style feature contributions (`top_drivers`), anchor provenance (`own`, `issuer`, `peer`, `rating`), recent peer bonds, and row-level rejection/outlier trails.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend & Inference** | Python 3.12, LightGBM 4.7, NumPy, Pandas, SciPy, PyArrow, Pydantic |
| **API & CLI** | FastAPI, Uvicorn, deterministic `illiquid` CLI |
| **Frontend** | React 18, TypeScript, Vite, TanStack Query / Table / Virtual, Recharts, Tailwind CSS |
| **Testing & Parity** | Pytest, Hypothesis (property-based testing), QuantLib (numerical parity), Vitest |
| **Reproducibility** | Multi-stage `Dockerfile` (digest-pinned base images), `uv.lock` (hash-pinned), `package-lock.json` |

---

## Architecture & Execution Flow

### Pipeline Stages

1. **Row-Level Input Validation (`illiquid.data.validation`)**
   - Validates `bonds`, `trades`, and `gsec_curve` (CSV or Parquet).
   - Malformed records (missing fields, invalid dates, maturity ≤ issue, unknown rating/day-count, price & yield both present/absent, out-of-range coupons/yields, duplicate IDs, trades outside bond life) are routed to `rejects.csv` with explicit reason codes rather than crashing the pipeline.

2. **Point-in-Time Truncation (`illiquid.engine.valuation`)**
   - `ValuationEngine.fit(as_of)` strictly filters trades to `trade_date < as_of` and curve points to `date <= as_of` before any feature, curve, or label computation runs, guaranteeing zero look-ahead leakage.

3. **G-Sec Yield Curve Book (`illiquid.market.curve`)**
   - Fits a per-date sovereign yield curve using **Nelson–Siegel** over a deterministic 63-point $\lambda \in [0.25, 8.0]$ grid (closed-form OLS per $\lambda$).
   - Filters non-finite or non-positive tenors and automatically falls back to monotone **PCHIP** interpolation (if Nelson–Siegel RMSE > 10 bp or < 3 tenors) or a **FlatCurve** (single point). Flags curve staleness > 5 business days.

4. **Spread Extraction & Two-Pass Outlier Filtering (`illiquid.features.labels`)**
   - Converts clean prices to YTM via a vectorized, bracketed, safeguarded Newton–Raphson solver (`illiquid.domain.pricing`) supporting `ACT/365F`, `ACT/ACT (ICMA)`, and `30/360` day counts, coupon frequencies $\{1, 2, 4\}$, short first stubs, and zero-coupon bonds.
   - Flags outlier prints in two passes against the bond's own recent spread net of the daily market move (using a $6 \times \text{MAD}$ rule with a 10 bp floor computed strictly from prior days), then aggregates clean prints into volume-weighted bond-day medians.

5. **Hierarchical Anchor & Point-in-Time Features (`illiquid.features.builder`, `illiquid.features.peers`)**
   - Assigns each bond a structural anchor following a strict priority chain:
     `own` (recent peer-relative spread median) $\rightarrow$ `issuer` (issuer residual shrunk toward sector mean) $\rightarrow$ `peer` (rating $\times$ tenor bucket median) $\rightarrow$ `rating` (expanding rating median).
   - Peer and rating tables apply cumulative-max isotonic smoothing across the rating ladder (`AAA` to `BBB-`) so spreads remain monotone in credit quality.
   - Classifies bonds into liquidity buckets by business days since last trade: `L1` ($\le 5$), `L2` ($\le 30$), `L3` ($\le 90$), `L4` ($> 90$).

6. **Residual Quantile Modeling & Matrix Baseline (`illiquid.models`)**
   - **Model A (`quantile_gbm.py`)**: Three deterministic LightGBM quantile regressors ($\tau \in \{0.05, 0.50, 0.95\}$) trained on the spread residual $(\text{observed spread} - \text{anchor})$, with time-split hyperparameter selection over up to 12 configurations.
   - **Model C (`baseline.py`)**: Matrix-pricing benchmark using recent peer medians by `rating × tenor × sector`, falling back to `rating × tenor` and `rating`.

7. **Conformal Calibration & Exact Cash-Flow Pricing (`illiquid.models.conformal`, `illiquid.engine.outputs`)**
   - **Mondrian CQR**: Computes nonconformity scores $\max(\hat{q}_{\text{lo}} - y, y - \hat{q}_{\text{hi}})$ on a held-out 60-business-day calibration window and extracts finite-sample quantiles per liquidity bucket (falling back to pooled scores when a bucket has $< 50$ calibration samples). Enforces nestedness across confidence levels regardless of query order.
   - **ACI (`AdaptiveAlpha`)**: Online step-size updates with `[0, 1]` bounds to prevent integrator windup during prolonged regime shifts.
   - Converts calibrated spread bounds back into clean/dirty prices via exact cash-flow discounting.

---

## Project Structure

```text
.
├── Dockerfile                  # Multi-stage builds: runtime, test, web, web-test, app
├── Makefile                    # One-command workflows for Docker and local execution
├── pytest.ini                  # Default fast test tier configuration
├── src/
│   ├── backend/
│   │   ├── pyproject.toml      # Package metadata & dependencies
│   │   ├── uv.lock             # Hash-pinned Python lockfile
│   │   └── illiquid/
│   │       ├── api/            # FastAPI app, routes, schemas, disk-backed run store
│   │       ├── data/           # Loaders, schema definitions, validation, synthetic market generator
│   │       ├── domain/         # Bond definitions, day counts, schedules, pricing & yield solver
│   │       ├── engine/         # ValuationEngine (fit/value/value_adhoc), config, output assembly
│   │       ├── eval/           # Walk-forward backtest, metrics, reporting, truth isolation
│   │       ├── features/       # Label extraction, outlier detection, point-in-time features, peers
│   │       ├── market/         # Per-date G-sec curve fitting (Nelson-Siegel / PCHIP / Flat)
│   │       ├── models/         # Quantile LightGBM, MatrixBaseline, Mondrian CQR & ACI
│   │       ├── util/           # Ordinal date utilities
│   │       ├── cli.py          # `illiquid` CLI entry point
│   │       └── runner.py       # Shared orchestration for CLI and API
│   └── frontend/               # React 18 + TypeScript + Vite web application
└── tests/
    ├── backend/
    │   ├── unit/               # Module-level unit and edge-case tests
    │   ├── property/           # Hypothesis pricing properties & QuantLib parity checks
    │   ├── invariants/         # System invariants (monotonicity, determinism, no look-ahead, truth isolation)
    │   ├── statistical/        # Finite-sample coverage & illiquidity width scaling
    │   ├── stress/             # Multi-seed regime scenarios, ACI recovery, 10k-bond throughput (slow)
    │   └── api/                # Endpoint, store, and OpenAPI contract drift tests
    └── frontend/               # Vitest + Testing Library UI and helper tests
```

---

## Setup & Execution

### One-Command Execution (Docker)

```bash
make run
```

Builds the pinned runtime container and runs the complete pipeline (`generate` $\rightarrow$ `value` $\rightarrow$ `backtest`) on synthetic evaluation data (seed 42, base scenario), writing outputs to `./outputs/`.

### Local Execution (with `uv`)

```bash
make run-local
```

### Value External Data

```bash
make value DATA=/path/to/inputs
```

Input directory must contain `bonds`, `trades`, and `gsec_curve` in CSV or Parquet format.

### CLI Reference

```bash
illiquid generate --out data/sample --seed 42 --scenario base
illiquid value    --data data/sample --out outputs [--valuation-date YYYY-MM-DD] [--coverage 0.8 0.9 0.95]
illiquid backtest --data data/sample --out outputs/backtest [--warmup-bd 250] [--refit-every-bd 21]
illiquid run      --out outputs [--data DIR] [--scenario base|rate_shock|credit_stress|downgrades|sparse] [--seed N]
illiquid serve    --port 8000 --bootstrap [--static-dir src/frontend/dist]
```

### Web Application

```bash
make serve        # Docker: FastAPI + built React UI at http://localhost:8000
make serve-local  # Local: builds frontend and starts Uvicorn on :8000
```

Pages include **Market Monitor** (virtualized bond blotter with rating/sector/bucket filters), **Bond Detail** (interval bands, SHAP drivers, peers, trade history), **Model Health** (backtest metrics & calibration curves), **Curve Explorer**, and **Workbench** (ad-hoc what-if pricing via `POST /api/price`).

---

## Testing

```bash
make test             # Fast tier: backend unit, property, invariant, statistical, API + frontend Vitest
make test-full        # Full tier: includes slow multi-seed stress and 10k-bond throughput suites
make docker-test      # Run fast-tier backend and frontend tests inside pinned Docker images
```

---

## Observed Benchmarks & Test Results

Measured on Linux x86_64 (12 vCPUs, Python 3.12.3, LightGBM 4.7.0) with `illiquid run --seed 42 --scenario base`:

- **End-to-End Wall Time**: **24.4 s** total (synthetic market: 865 live bonds valued as of `2025-12-01`, 24,069 trades, 139 outliers flagged, 18,213 training / 2,484 calibration bond-days).
- **Walk-Forward Backtest (10,656 out-of-sample bond-days)**:

| Model | Bucket | $n$ | MAE (bp) | Cov 80% | Cov 90% | Cov 95% | ACI 90% | Width 90% (bp) |
|---|---|---|---|---|---|---|---|---|
| **A (CQR-GBM)** | L1 | 5,427 | 22.7 | 0.800 | 0.901 | 0.950 | 0.900 | 95.8 |
| **A (CQR-GBM)** | L2 | 3,598 | 32.3 | 0.802 | 0.901 | 0.950 | 0.900 | 133.6 |
| **A (CQR-GBM)** | L3 | 1,071 | 44.9 | 0.800 | 0.894 | 0.950 | 0.896 | 179.3 |
| **A (CQR-GBM)** | L4 | 560 | 54.2 | 0.780 | 0.896 | 0.941 | 0.896 | 228.2 |
| **A (CQR-GBM)** | **ALL** | **10,656** | **29.8** | **0.800** | **0.900** | **0.949** | **0.900** | **123.9** |
| C (Matrix) | ALL | 10,656 | 41.5 | 0.792 | 0.898 | 0.948 | 0.900 | 187.3 |

- **Automated Test Suites**:
  - Frontend (Vitest): **26 passed** across 8 test files.
  - Backend (Pytest fast tier): **289 passed** (plus 4 newly added unit tests for curve filtering and conformal/ACI edge cases, verified after final edits).
