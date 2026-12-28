# Security Policy

## Scope & Threat Model

`hybrid-ml-scheduler` is an offline, deterministic DAG scheduler and discrete-event simulator. It reads a single UTF-8 JSON v1 request from `stdin`, computes and independently verifies a schedule, and emits a single JSON v1 response on `stdout`.

- **Zero external crates:** `[dependencies]` in `Cargo.toml` is empty; the JSON v1 codec (`src/wire.rs`) and all scheduling/online-learning math use only the Rust standard library.
- **No privileged I/O:** No network sockets, shell invocation, dynamic code loading, credential storage, or live hardware dispatch.
- **Python adapter isolation:** `python/scheduler.py` invokes the compiled binary via `subprocess.run(..., shell=False)` with explicit executable paths, argument arrays, and bounded timeouts.

## Safety & Resource Invariants

The library and CLI enforce hard bounds against untrusted or adversarial inputs before heavy allocation or computation:

| Boundary | Enforcement |
| --- | --- |
| Payload size | `Limits::max_input_bytes` (default `16 MiB`) enforced on `stdin`, `parse_json`, and `decode_request` |
| JSON nesting | `MAX_JSON_DEPTH = 64`; duplicate object keys, unknown fields, and trailing tokens rejected |
| Graph dimensions | `max_tasks = 10_000`, `max_devices = 256`, `max_edges = 100_000`, `max_features = 64` checked early during decode and validation |
| Identifiers & kinds | `max_id_len = 128`, `MAX_DEVICE_KIND_LEN = 128`; empty strings, whitespace, and control characters rejected prior to normalization |
| Warmup observations | `MAX_OBSERVATIONS = 100_000` enforced in `decode_request` and `validate_observations` |
| Arithmetic & numerics | Checked `u64`/`u128` timestamp and rank math; finite-value checks, bounded context norms (`<= 1e3`), and Sherman-Morrison positive-definiteness guards |
| Post-schedule verification | Every returned schedule is independently verified for eligibility, memory capacity, precedence, non-overlap, and exact makespan |

## Supported Versions

Security fixes are applied to the latest `main` branch and current minor release series.

## Reporting a Vulnerability

Please report suspected security defects, panics on untrusted inputs, or resource-exhaustion issues privately through GitHub Security Advisories on `anuragmanoj/hybrid-ml-scheduler`. Include a minimal JSON payload or Rust test case reproducing the issue and the observed exit code or failure behavior.
