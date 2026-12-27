# Architecture Decisions

This log records material technical decisions for `hybrid-ml-scheduler`.

## ADR-001: Zero-dependency Rust 2021 standard-library implementation
- Status: Accepted
- Date: 2026-12-27
- Summary: Keep `[dependencies]` empty and implement a strict JSON v1 codec in `src/wire.rs` using only the Rust standard library.
- Rationale: Eliminates external crate resolution, keeps clean debug compilation fast, and avoids supply-chain surface for a stdin/stdout offline scheduler.
- Alternatives considered: Pulling `serde` and `serde_json` adds compile overhead and transitive dependencies without adding scheduling safety.

## ADR-002: Fixed-point upward ranks for cross-language HEFT parity
- Status: Accepted
- Date: 2026-12-27
- Summary: Compute HEFT mean duration, mean transfer latency, and upward ranks in exact `u128` integer math scaled by `1_000_000` (picosecond-resolution `10^-6 us`).
- Rationale: Binary floating-point rounding differs across languages and magnitudes; integer half-up rounding guarantees identical rank ordering and tie-breaking in Rust and Python.
- Alternatives considered: Raw `f64` upward ranks risk last-bit drift when summing fractional device averages across heterogeneous tasks.

## ADR-003: Strict separation of predicted and observed runtimes
- Status: Accepted
- Date: 2026-12-27
- Summary: Scheduling policies read only released tasks, cold-start estimates, and completed `Observation` records; actual execution durations are consumed only when simulated completion events fire.
- Rationale: Prevents future-data leakage when evaluating online RLS and LinUCB policies against deterministic HEFT baselines.
- Alternatives considered: Exposing actual runtimes at dispatch time would invalidate online evaluation.

## ADR-004: Offline JSON v1 CLI boundary with explicit exit codes
- Status: Accepted
- Date: 2026-12-27
- Summary: Restrict execution to `simulate` and `plan` modes over bounded stdin/stdout JSON v1 with no shell, network, or live device dispatch. Exit codes are `0` (ok), `2` (invalid input), `3` (infeasible), and `4` (internal error).
- Rationale: Keeps integration deterministic, auditable, and safe to invoke from a standard-library Python adapter using `subprocess.run(..., shell=False)`.
- Alternatives considered: In-process FFI bindings complicate memory safety and subprocess parity benchmarking.
