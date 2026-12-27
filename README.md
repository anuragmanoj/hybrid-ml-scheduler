# hybrid-ml-scheduler

Deterministic heterogeneous DAG task scheduler written in zero-dependency Rust 2021.

## Scope

- Offline scheduling and simulation only (`plan` and `simulate` modes).
- No network access, shell execution, credentials, or live device dispatch.
- Policies: `fifo_eft`, `heft`, `rls_heft` (online recursive least squares runtime prediction), and `linucb` (contextual bandit with Sherman-Morrison inverse caching).
- Wire format: strict JSON v1 over bounded stdin/stdout with independent schedule verification.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Valid schedule produced and independently verified |
| `2` | Invalid input, schema error, cycle, or invalid parameters |
| `3` | Infeasible workload (no eligible device satisfies memory limit) |
| `4` | Internal verification or runtime error |

## Milestones

Tracked across issues `#1` through `#6`: domain and safety, core engine, adaptive policies, JSON v1 interface, verification suite, and parity benchmarks.

## License

MIT — see [LICENSE](LICENSE).
