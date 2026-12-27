"""Smoke tests for the standard-library Python scheduler adapter."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from scheduler import SchedulerError, run_scheduler  # noqa: E402


def _ensure_debug_binary() -> Path:
    binary = ROOT / "target" / "debug" / "hybrid-ml-scheduler"
    if not binary.exists():
        subprocess.run(["cargo", "build"], cwd=ROOT, check=True)
    return binary


def _sample_request(mode: str = "plan", policy: str = "heft") -> dict:
    return {
        "version": 1,
        "mode": mode,
        "policy": policy,
        "seed": 42,
        "devices": [
            {"id": "cpu0", "kind": "cpu", "memory_bytes": 1024, "available_us": 0},
            {"id": "gpu0", "kind": "gpu", "memory_bytes": 2048, "available_us": 0},
        ],
        "tasks": [
            {
                "id": "t1",
                "arrival_us": 0,
                "memory_bytes": 512,
                "eligible": ["cpu0", "gpu0"],
                "est_duration_us": {"cpu0": 10, "gpu0": 4},
                "features": [1.0, 0.0],
                "parents": [],
            },
            {
                "id": "t2",
                "arrival_us": 0,
                "memory_bytes": 1536,
                "eligible": ["gpu0"],
                "est_duration_us": {"gpu0": 6},
                "features": [0.0, 1.0],
                "parents": ["t1"],
            },
        ],
        "edges": [{"parent": "t1", "child": "t2", "transfer_us": 3}],
    }


class AdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.binary = _ensure_debug_binary()

    def test_plan_heft_round_trip(self) -> None:
        res = run_scheduler(_sample_request("plan", "heft"), self.binary)
        self.assertEqual(res["version"], 1)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["makespan_us"], 10)
        self.assertTrue(res["metrics"]["schedule_verified"])

    def test_invalid_mode_returns_exit_2(self) -> None:
        req = _sample_request("exec", "heft")
        with self.assertRaises(SchedulerError) as ctx:
            run_scheduler(req, self.binary)
        self.assertEqual(ctx.exception.exit_code, 2)

    def test_infeasible_memory_returns_exit_3(self) -> None:
        req = _sample_request("plan", "heft")
        req["tasks"][1]["memory_bytes"] = 4096
        with self.assertRaises(SchedulerError) as ctx:
            run_scheduler(req, self.binary)
        self.assertEqual(ctx.exception.exit_code, 3)

    def test_rejects_nan_and_non_dict_input(self) -> None:
        req = _sample_request("plan", "heft")
        req["tasks"][0]["features"] = [float("nan"), 0.0]
        with self.assertRaises(ValueError):
            run_scheduler(req, self.binary)
        with self.assertRaises(TypeError):
            run_scheduler("not-a-dict", self.binary)  # type: ignore[arg-type]

    def test_relative_binary_resolves_without_path_lookup(self) -> None:
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            decoy_dir = Path(tmp) / "bin"
            decoy_dir.mkdir()
            decoy = decoy_dir / "hybrid-ml-scheduler"
            decoy.write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
            decoy.chmod(0o755)
            prev_cwd = os.getcwd()
            prev_path = os.environ.get("PATH", "")
            try:
                os.chdir(self.binary.parent)
                os.environ["PATH"] = f"{decoy_dir}:{prev_path}"
                res = run_scheduler(_sample_request("plan", "heft"), Path("./hybrid-ml-scheduler"))
                self.assertEqual(res["status"], "ok")
            finally:
                os.chdir(prev_cwd)
                os.environ["PATH"] = prev_path

    def test_baseline_rejects_duplicates_and_u64_overflow(self) -> None:
        sys.path.insert(0, str(ROOT / "benchmarks"))
        import baseline  # noqa: E402

        dup_dev = _sample_request("plan", "heft")
        dup_dev["devices"].append(dict(dup_dev["devices"][0]))
        with self.assertRaises(ValueError):
            baseline.schedule_heft(dup_dev)

        dup_task = _sample_request("plan", "heft")
        dup_task["tasks"].append(dict(dup_task["tasks"][0]))
        with self.assertRaises(ValueError):
            baseline.schedule_heft(dup_task)

        overflow_req = _sample_request("plan", "heft")
        bad_assignments = [
            {"task_id": "t1", "device_id": "gpu0", "start_us": (1 << 64), "finish_us": (1 << 64) + 4},
            {"task_id": "t2", "device_id": "gpu0", "start_us": (1 << 64) + 4, "finish_us": (1 << 64) + 10},
        ]
        with self.assertRaises(ValueError):
            baseline.verify_schedule(overflow_req, bad_assignments, (1 << 64) + 10)


if __name__ == "__main__":
    unittest.main()
