# hybrid-ml-scheduler

Deterministic heterogeneous DAG task scheduler written in zero-dependency Rust 2021.

## Scope & Safety

- Offline scheduling and simulation only (`plan` and `simulate` modes).
- Zero external crates (`[dependencies]` is empty); strict RFC 8259 JSON v1 codec in `src/wire.rs`.
- No network access, shell execution, credentials, or live device dispatch.
- Enforces checked `u64` timestamps and bytes, bounded input/graph/feature dimensions, strict duplicate-key and unknown-field rejection, DAG acyclicity, memory feasibility, and independent post-schedule verification.
- Policies: `fifo_eft`, `heft` (exact `10^-6 us` fixed-point upward ranks), `rls_heft` (online per-device-class recursive least squares runtime prediction), and `linucb` (contextual bandit with Sherman-Morrison inverse caching).

## CLI Usage & Exit Codes

Pass a single JSON v1 object on `stdin`; receive a single JSON v1 object on `stdout`:

```bash
cargo build --release --locked
./target/release/hybrid-ml-scheduler < tests/fixtures/tiny_dag.json
```

| Code | Meaning |
| --- | --- |
| `0` | Valid schedule produced and independently verified |
| `2` | Invalid input, JSON error, cycle, unknown field, or invalid parameters |
| `3` | Infeasible workload (no eligible device satisfies memory limit) |
| `4` | Internal verification or stdout write failure |

## Python Adapter

`python/scheduler.py` invokes the compiled binary via `subprocess.run(..., shell=False)` with resolved executable paths, argument arrays, bounded timeouts, and captured output:

```bash
python3 tests/test_adapter.py -v
```

## Verification & Benchmarks

```bash
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
cargo build --release --locked
python3 benchmarks/bench.py --verify --seed 42 --sizes 10,100,1000 --repeats 3
python3 benchmarks/bench.py --seed 42 --sizes 100,1000,2000 --repeats 9
```

Measured on `Apple M4 Max` (`arm64`, 14 cores), `rustc 1.96.0`, Python `3.12.7` (seed `42`, 9 repeats, 3 warmups; full table in [benchmarks/results/latest.md](benchmarks/results/latest.md)):

- Clean debug compile: `1538.69 ms`
- Acceptance checks: `schedule_violations=0`, `heft_assignment_mismatches=0`, `deterministic_replay_mismatches=0`
- Subprocess median speedup vs pure-Python HEFT baseline: `6.65x–6.87x` (`100` tasks), `2.33x–3.59x` (`1000` tasks), `2.94x–3.41x` (`2000` tasks)

## License

MIT — see [LICENSE](LICENSE).
