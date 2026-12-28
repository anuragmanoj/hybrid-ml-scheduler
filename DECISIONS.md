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

## ADR-005: Bounded model dimensions and Sherman-Morrison cancellation guards
- Status: Accepted
- Date: 2026-12-27
- Summary: Cap online model dimensions at `128`, use checked arithmetic for buffer allocation sizes, uniformly bound LinUCB context vector norms (`<= 1e3`), and reject rank-1 updates whose leverage (`x^T A^-1 x > 1e9`) or resulting diagonal (`<= 1e-12`) threatens positive definiteness.
- Rationale: Prevents integer overflow panics on adversarial inputs and prevents silent inverse collapse under tiny regularization (`alpha = 2^-54`).
- Alternatives considered: Clamping negative covariance diagonals to zero silently masks lost positive definiteness.

## ADR-006: Subprocess parity benchmark methodology
- Status: Accepted
- Date: 2026-12-27
- Summary: Benchmark the release Rust CLI against an independent pure-Python stdlib HEFT baseline over identical JSON v1 stdin/stdout payloads using `time.perf_counter_ns()`, 3 warmups, alternating execution order, and exact assignment/timestamp parity checks.
- Rationale: Measures end-to-end boundary overhead alongside scheduling throughput while preventing ordering bias and silent heuristic drift. On Apple M4 Max (`arm64`), clean debug compilation measured `1538.69 ms` and zero parity or schedule violations occurred across sizes `10..2000`.
- Alternatives considered: In-process microbenchmarks exclude JSON codec and subprocess invocation costs relevant to callers.

## ADR-007: Pre-allocation boundary bounds for v0.2 hardening
- Status: Accepted
- Date: 2026-12-28
- Summary: Enforce `MAX_DEVICE_KIND_LEN = 128` and character checks before allocating in `DeviceKind::from_str`, validate `DeviceKind::Custom` in `validate_devices`, cap warmup observations at `MAX_OBSERVATIONS = 100_000`, enforce `Limits` array/feature counts before element decoding in `decode_request`, and bound `parse_json` with `parse_json_with_limit`.
- Rationale: Eliminates multi-megabyte double allocations and unbounded warmup/decode work when library entry points are invoked directly on untrusted inputs.
- Alternatives considered: Relying only on CLI `stdin` caps leaves direct library callers exposed to oversized strings and arrays.
