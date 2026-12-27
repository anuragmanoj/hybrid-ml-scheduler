"""Seeded workload parity verification and subprocess timing benchmark harness."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASELINE_SCRIPT = ROOT / "benchmarks" / "baseline.py"
RUST_RELEASE_BIN = ROOT / "target" / "release" / "hybrid-ml-scheduler"
RESULTS_DIR = ROOT / "benchmarks" / "results"
WORKLOAD_KINDS = ("cpu_heavy", "gpu_heavy", "mixed", "chain", "fork_join")


def _devices() -> list[dict[str, Any]]:
    return [
        {"id": "cpu0", "kind": "cpu", "memory_bytes": 16384, "available_us": 0},
        {"id": "cpu1", "kind": "cpu", "memory_bytes": 16384, "available_us": 0},
        {"id": "gpu0", "kind": "gpu", "memory_bytes": 32768, "available_us": 0},
        {"id": "npu0", "kind": "npu", "memory_bytes": 8192, "available_us": 0},
    ]


def generate_workload(kind: str, size: int, seed: int) -> dict[str, Any]:
    """Generate a deterministic JSON v1 HEFT planning request."""
    rng = random.Random(f"{seed}:{kind}:{size}")
    devices = _devices()
    tasks: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for i in range(size):
        tid = f"t{i:05d}"
        if kind == "cpu_heavy":
            elig = ["cpu0", "cpu1", "gpu0"] if rng.random() < 0.35 else ["cpu0", "cpu1"]
            mem = rng.choice([512, 1024, 2048])
        elif kind == "gpu_heavy":
            elig = ["cpu0", "gpu0"] if rng.random() < 0.7 else ["gpu0", "npu0"]
            mem = rng.choice([1024, 4096, 8192])
        else:
            pool = ["cpu0", "cpu1", "gpu0", "npu0"]
            k = rng.randint(1, len(pool))
            elig = sorted(rng.sample(pool, k))
            mem = rng.choice([512, 1024, 2048, 4096])

        durs: dict[str, int] = {}
        for did in elig:
            if did.startswith("cpu"):
                base = rng.randint(80, 240)
            elif did.startswith("gpu"):
                base = rng.randint(20, 120) if kind != "cpu_heavy" else rng.randint(60, 200)
            else:
                base = rng.randint(30, 140)
            durs[did] = base

        tasks.append(
            {
                "id": tid,
                "arrival_us": (i // 4) * rng.randint(0, 10),
                "memory_bytes": mem,
                "eligible": elig,
                "est_duration_us": durs,
                "features": [
                    round(rng.uniform(0.1, 2.0), 4),
                    round(rng.uniform(0.1, 2.0), 4),
                ],
                "parents": [],
            }
        )

    if kind == "chain":
        for i in range(1, size):
            edges.append(
                {
                    "parent": f"t{i - 1:05d}",
                    "child": f"t{i:05d}",
                    "transfer_us": rng.randint(5, 40),
                }
            )
    elif kind == "fork_join":
        width = max(2, int(math.sqrt(size)))
        for i in range(1, size):
            layer_start = ((i - 1) // width) * width
            if i <= width:
                parent_idx = 0
            elif i == size - 1:
                for p in range(max(0, size - 1 - width), size - 1):
                    edges.append(
                        {
                            "parent": f"t{p:05d}",
                            "child": f"t{i:05d}",
                            "transfer_us": rng.randint(5, 35),
                        }
                    )
                continue
            else:
                prev_lo = max(0, layer_start - width)
                prev_hi = max(prev_lo + 1, layer_start)
                parent_idx = rng.randint(prev_lo, prev_hi - 1)
            edges.append(
                {
                    "parent": f"t{parent_idx:05d}",
                    "child": f"t{i:05d}",
                    "transfer_us": rng.randint(5, 35),
                }
            )
    else:
        for i in range(1, size):
            lo = max(0, i - 16)
            fan_in = rng.randint(0, min(2, i - lo))
            chosen = rng.sample(range(lo, i), fan_in)
            for p in sorted(chosen):
                edges.append(
                    {
                        "parent": f"t{p:05d}",
                        "child": f"t{i:05d}",
                        "transfer_us": rng.randint(5, 50),
                    }
                )

    return {
        "version": 1,
        "mode": "plan",
        "policy": "heft",
        "seed": seed,
        "devices": devices,
        "tasks": tasks,
        "edges": edges,
    }


def _invoke(cmd: list[str], payload: bytes, timeout_s: float = 60.0) -> tuple[int, dict[str, Any]]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        cmd,
        input=payload,
        capture_output=True,
        timeout=timeout_s,
        shell=False,
        check=False,
    )
    elapsed_ns = time.perf_counter_ns() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {proc.stdout.decode(errors='replace')}")
    return elapsed_ns, json.loads(proc.stdout.decode("utf-8"))


def _percentile(values: list[int], pct: float) -> int:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _hardware_info() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        res = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            cpu = res.stdout.strip()
    rustc = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=False).stdout.strip()
    cargo = subprocess.run(["cargo", "--version"], capture_output=True, text=True, check=False).stdout.strip()
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "rustc": rustc,
        "cargo": cargo,
        "python": platform.python_version(),
    }


def _measure_clean_debug_compile_ms() -> float:
    with tempfile.TemporaryDirectory(prefix="hms-compile-") as tmp:
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = tmp
        t0 = time.perf_counter_ns()
        res = subprocess.run(
            ["cargo", "build", "--locked"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if res.returncode != 0:
            raise RuntimeError(f"clean debug build failed: {res.stderr}")
    return round(elapsed_ms, 2)


def run_suite(
    sizes: list[int],
    seed: int,
    repeats: int,
    verify_only: bool,
) -> dict[str, Any]:
    rust_cmd = [str(RUST_RELEASE_BIN.resolve(strict=True))]
    py_cmd = [sys.executable, str(BASELINE_SCRIPT.resolve(strict=True))]

    schedule_violations = 0
    heft_assignment_mismatches = 0
    deterministic_replay_mismatches = 0
    rows: list[dict[str, Any]] = []

    kinds = WORKLOAD_KINDS
    warmups = 1 if verify_only else 3

    for size in sizes:
        for kind in kinds:
            req = generate_workload(kind, size, seed)
            payload = json.dumps(req, separators=(",", ":")).encode("utf-8")

            for _ in range(warmups):
                _invoke(rust_cmd, payload)
                _invoke(py_cmd, payload)

            rs_times: list[int] = []
            py_times: list[int] = []
            ref_assignments: list[dict[str, Any]] | None = None
            ref_makespan = 0

            for rep in range(repeats):
                if rep % 2 == 0:
                    rs_ns, rs_out = _invoke(rust_cmd, payload)
                    py_ns, py_out = _invoke(py_cmd, payload)
                else:
                    py_ns, py_out = _invoke(py_cmd, payload)
                    rs_ns, rs_out = _invoke(rust_cmd, payload)

                if not rs_out.get("metrics", {}).get("schedule_verified"):
                    schedule_violations += 1
                if not py_out.get("metrics", {}).get("schedule_verified"):
                    schedule_violations += 1
                if rs_out["assignments"] != py_out["assignments"] or rs_out["makespan_us"] != py_out["makespan_us"]:
                    heft_assignment_mismatches += 1
                if ref_assignments is None:
                    ref_assignments = rs_out["assignments"]
                    ref_makespan = rs_out["makespan_us"]
                elif rs_out["assignments"] != ref_assignments or rs_out["makespan_us"] != ref_makespan:
                    deterministic_replay_mismatches += 1

                rs_times.append(rs_ns)
                py_times.append(py_ns)

            rs_med = int(statistics.median(rs_times))
            py_med = int(statistics.median(py_times))
            rows.append(
                {
                    "workload": kind,
                    "tasks": size,
                    "edges": len(req["edges"]),
                    "makespan_us": ref_makespan,
                    "rust_median_ms": round(rs_med / 1_000_000.0, 3),
                    "rust_p95_ms": round(_percentile(rs_times, 95.0) / 1_000_000.0, 3),
                    "rust_tasks_per_s": round(size / (rs_med / 1_000_000_000.0), 1),
                    "python_median_ms": round(py_med / 1_000_000.0, 3),
                    "python_p95_ms": round(_percentile(py_times, 95.0) / 1_000_000.0, 3),
                    "python_tasks_per_s": round(size / (py_med / 1_000_000_000.0), 1),
                    "speedup": round(py_med / rs_med, 2) if rs_med > 0 else 0.0,
                }
            )

    summary = {
        "version": 1,
        "seed": seed,
        "repeats": repeats,
        "warmups": warmups,
        "acceptance": {
            "schedule_violations": schedule_violations,
            "heft_assignment_mismatches": heft_assignment_mismatches,
            "deterministic_replay_mismatches": deterministic_replay_mismatches,
        },
        "environment": _hardware_info(),
        "clean_debug_compile_ms": None if verify_only else _measure_clean_debug_compile_ms(),
        "results": rows,
    }
    return summary


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    acc = report["acceptance"]
    lines = [
        "# Benchmark Results",
        "",
        f"- Seed: `{report['seed']}` | Repeats: `{report['repeats']}` | Warmups: `{report['warmups']}`",
        f"- Hardware: `{env['cpu']}` ({env['cpu_count']} cores, `{env['machine']}`)",
        f"- Toolchains: `{env['rustc']}` | `{env['cargo']}` | Python `{env['python']}`",
        f"- Clean debug compile: `{report['clean_debug_compile_ms']} ms`",
        (
            f"- Acceptance: `schedule_violations={acc['schedule_violations']}`, "
            f"`heft_assignment_mismatches={acc['heft_assignment_mismatches']}`, "
            f"`deterministic_replay_mismatches={acc['deterministic_replay_mismatches']}`"
        ),
        "",
        "| Workload | Tasks | Edges | Makespan (us) | Rust med (ms) | Rust p95 (ms) | Python med (ms) | Python p95 (ms) | Speedup |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["results"]:
        lines.append(
            f"| {r['workload']} | {r['tasks']} | {r['edges']} | {r['makespan_us']} | "
            f"{r['rust_median_ms']:.3f} | {r['rust_p95_ms']:.3f} | "
            f"{r['python_median_ms']:.3f} | {r['python_p95_ms']:.3f} | {r['speedup']:.2f}x |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="HEFT parity and timing benchmarks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sizes", type=str, default="100,1000,2000")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    report = run_suite(sizes=sizes, seed=args.seed, repeats=args.repeats, verify_only=args.verify)
    if args.write or not args.verify:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "latest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (RESULTS_DIR / "latest.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["acceptance"]))
    acc = report["acceptance"]
    if any(acc[k] != 0 for k in acc):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
