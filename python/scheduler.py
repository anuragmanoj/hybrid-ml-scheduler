"""Standard-library subprocess adapter for the hybrid-ml-scheduler CLI."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

MAX_PAYLOAD_BYTES = 16 * 1024 * 1024


class SchedulerError(RuntimeError):
    """Raised when the scheduler binary rejects a request or fails execution."""

    def __init__(self, exit_code: int, code: str, message: str) -> None:
        super().__init__(f"[{exit_code}:{code}] {message}")
        self.exit_code = exit_code
        self.code = code
        self.message = message


def _validate_binary(binary: str | os.PathLike[str]) -> str:
    path = Path(binary)
    if not path.is_file():
        raise FileNotFoundError(f"scheduler binary not found: {path}")
    if not os.access(path, os.X_OK):
        raise PermissionError(f"scheduler binary is not executable: {path}")
    return str(path.resolve(strict=True))


def run_scheduler(
    request: dict[str, Any],
    binary: str | os.PathLike[str],
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Invoke the scheduler binary over stdin/stdout with shell=False."""
    if not isinstance(request, dict):
        raise TypeError("request must be a dict")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")

    exe = _validate_binary(binary)
    payload = json.dumps(request, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"request payload exceeds {MAX_PAYLOAD_BYTES} bytes")

    completed = subprocess.run(
        [exe],
        input=payload,
        capture_output=True,
        timeout=timeout_s,
        shell=False,
        check=False,
    )
    stdout_text = completed.stdout.decode("utf-8", errors="replace").strip()
    if not stdout_text:
        stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
        raise SchedulerError(
            completed.returncode,
            "empty_response",
            stderr_text or "scheduler returned empty stdout",
        )

    try:
        response = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        raise SchedulerError(
            completed.returncode,
            "invalid_json",
            f"failed to decode scheduler output: {exc}",
        ) from exc

    if not isinstance(response, dict):
        raise SchedulerError(
            completed.returncode,
            "invalid_response",
            "scheduler output must be a JSON object",
        )

    if completed.returncode != 0 or response.get("status") != "ok":
        err = response.get("error") if isinstance(response.get("error"), dict) else {}
        raise SchedulerError(
            completed.returncode,
            str(err.get("code", "unknown_error")),
            str(err.get("message", "scheduler failed")),
        )

    return response
