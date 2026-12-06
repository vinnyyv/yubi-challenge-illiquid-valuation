# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Vinay Singh  
**Institution & Roll Identifier:** VIT Bhopal | 23BCY10336  
**GitHub Repository Link:** https://github.com/vinnyyv/yubi-challenge-illiquid-valuation  
**Target Commit Hash:** `[INSERT FINAL COMMIT SHA]`

## 1. Problem Definition

Illiquid assets lack frequent and reliable market transactions, making their fair valuation difficult. The objective is to estimate defensible bond prices while quantifying uncertainty, accounting for liquidity and market conditions, and preventing look-ahead bias during historical evaluation.

## 2. Solution Approach with Use Case

1. The user supplies bond and market data through the application.
2. The system validates inputs and prepares relevant market and credit information.
3. The valuation engine estimates bond prices and uncertainty intervals.
4. Users can inspect valuation outputs through the frontend.
5. Historical backtesting evaluates valuation accuracy and interval calibration.

The solution prioritizes model-based valuation, calibrated uncertainty, and reproducible evaluation over static lookup-based estimates.

## 3. User Interface Design

The React frontend provides an interface for interacting with valuation workflows and viewing results. The backend exposes API endpoints for valuation and run-related operations, keeping presentation separate from quantitative processing.

## 4. System Architecture & Technical Approach

The architecture separates the frontend, API layer, valuation engine, and quantitative evaluation pipeline.

Bond valuation uses fixed-income pricing conventions, yield curves, and discounted cash flows. Curve fitting filters invalid tenors, including non-finite and non-positive values. Pricing calculations are tested against QuantLib for numerical parity.

Uncertainty estimation uses conformal calibration and Adaptive Conformal Inference (ACI). Interval construction enforces valid bounds and nesting, while deterministic simulation supports reproducible backtesting.

## 5. Invariants, Concurrency & Edge Conditions

Automated tests cover:

- Yield-price monotonicity and price-yield round-tripping.
- Zero-coupon and par-bond pricing checks.
- Dirty price = clean price + accrued interest.
- Numerical parity with QuantLib.
- Valid prediction bounds and nested uncertainty intervals.
- Coverage requirements and increasing interval width with illiquidity.
- Rating monotonicity, deterministic outputs, row-order invariance, and finite live-bond valuations.
- Look-ahead leakage prevention and robustness to invalid curve inputs.

The full backend suite passed **308 tests**, including property-based, stress, multi-seed, and throughput tests. A dedicated simultaneous API-request concurrency stress test has not yet been performed.

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** Linux x86_64, Python 3.12.3, 12 vCPUs. Benchmarks use synthetic generated bond and market data.

Five base-scenario seeds (7, 42, 99, 101, 2025) completed end-to-end in **21.05–32.52 seconds** per run.

Across these runs, Model A reduced point MAE by approximately **28–32%** and narrowed 90% prediction interval width by approximately **34–36%** compared with Model C. Empirical coverage remained close to nominal 80%, 90%, and 95% levels.

The seed-42 run evaluated 10,656 out-of-sample observations. The frontend suite passed **26 tests**.

## 7. Trade-Off Analysis & Scalability Limits

The design prioritizes modularity, deterministic execution, and reproducibility over unrestricted runtime flexibility. Synthetic data enables repeatable testing but cannot represent every real-world market regime.

A 10,000-bond fit-and-value throughput test is available; however, a complete 10×-scale walk-forward backtest has not been benchmarked. At larger scales, repeated curve fitting and historical recalculation are potential bottlenecks. Proposed improvements include caching reusable curve calculations, parallelizing independent valuation batches, and partitioning historical backtests.

## 8. AI Assistance Audit Log

**AI tool used:** Claude, as a development assistant.

**Flawed logic identified:** An interval-construction implementation relied on the order in which confidence levels were supplied. This could produce incorrectly nested prediction intervals when confidence levels were requested in a different order.

**Diagnosis and correction:** The issue was identified through edge-case testing. The implementation was corrected to enforce interval nesting independently of input order, and regression tests were added for unsorted confidence-level queries.

All reported benchmark and test results are from local execution. Docker-based execution has not yet been verified.
