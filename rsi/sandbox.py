#!/usr/bin/env python3
"""Run one untrusted command inside an ephemeral working directory.

Input request:
  {"argv": ["python3", "script.py"], "timeout_s": 5, "memory_mib": 512}
Optional fields: max_output_bytes (default 65536).

The output receipt contains status, exit code, elapsed time, and capped stdout/
stderr hashes and byte counts, not raw untrusted text. The temporary directory is
removed before return. Run this inside Docker with --network none for network
isolation; subprocess limits alone do not disable network access.

Exit codes: 0 passed, 4 command failed, 5 timed out, 2 invalid request/output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any


def _positive_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return float(value)


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _stream_info(path: Path, cap: int) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "truncated_to_receipt_cap": len(data) > cap,
    }


def run_sandbox(request: dict[str, Any]) -> dict[str, Any]:
    argv = request.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and x for x in argv):
        raise ValueError("argv must be a non-empty array of non-empty strings")
    timeout_s = _positive_number(request.get("timeout_s", 5), "timeout_s")
    memory_mib = _positive_int(request.get("memory_mib", 512), "memory_mib")
    output_cap = _positive_int(request.get("max_output_bytes", 65536), "max_output_bytes")
    memory_bytes = memory_mib * 1024 * 1024
    cpu_seconds = max(1, math.ceil(timeout_s) + 1)

    with tempfile.TemporaryDirectory(prefix="rsi-eval-sandbox-") as raw_tmp:
        tmp = Path(raw_tmp)
        stdout_path = tmp / "stdout.bin"
        stderr_path = tmp / "stderr.bin"

        def apply_limits() -> None:
            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
            resource.setrlimit(resource.RLIMIT_FSIZE, (output_cap, output_cap))
            resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
            resource.setrlimit(resource.RLIMIT_NPROC, (128, 128))

        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "HOME": str(tmp),
            "TMPDIR": str(tmp),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        started = time.monotonic()
        timed_out = False
        with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file:
            process = subprocess.Popen(
                argv,
                cwd=tmp,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
                start_new_session=True,
                preexec_fn=apply_limits,
            )
            try:
                return_code = process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                return_code = None
        elapsed_s = round(time.monotonic() - started, 4)
        status = "timeout" if timed_out else ("passed" if return_code == 0 else "failed")
        return {
            "v": 1,
            "status": status,
            "exit_code": return_code,
            "timed_out": timed_out,
            "elapsed_s": elapsed_s,
            "limits": {
                "timeout_s": timeout_s,
                "memory_mib": memory_mib,
                "max_output_bytes": output_cap,
                "network": "container_required",
            },
            "stdout": _stream_info(stdout_path, output_cap),
            "stderr": _stream_info(stderr_path, output_cap),
            "workspace_removed": True,
        }


def _write_new_receipt(path: Path, receipt: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink output: {path}")
    for ancestor in (path.parent, *path.parent.parents):
        if ancestor.is_symlink():
            raise ValueError(f"Refusing symlink output ancestor: {ancestor}")
        if ancestor == ancestor.parent:
            break
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite existing receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="Input JSON object.")
    parser.add_argument("--output", type=Path, required=True, help="New output JSON receipt.")
    args = parser.parse_args()
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        if not isinstance(request, dict):
            raise ValueError("request must be a JSON object")
        receipt = run_sandbox(request)
        _write_new_receipt(args.output, receipt)
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        if receipt["status"] == "timeout":
            return 5
        return 0 if receipt["status"] == "passed" else 4
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "SANDBOX_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
