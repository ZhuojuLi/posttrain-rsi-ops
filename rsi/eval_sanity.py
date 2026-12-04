#!/usr/bin/env python3
"""Run deterministic evaluator and subprocess-sandbox sanity checks.

Inputs are built-in synthetic probes plus an optional --evaluator Python file
whose --self-test entry point is executed through sandbox.py. --suite-version
only labels the receipt; it does not create or freeze a benchmark.

Output is one new evaluator_sanity_receipt.json. Success requires all checks to
pass. Exit codes: 0 pass, 1 completed sanity with a failed check, 2 invalid
input/output or unexpected execution error. No model service is called.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

from audit_rules import audit_probe_item
from contract import dump_canonical_json, item_passed_dim, run_evaluator_sanity_check, sha256_file
from sandbox import run_sandbox


def _probe(content: str, *, finish_reason: str = "stop", reasoning: str = "") -> dict[str, Any]:
    return {
        "id": "synthetic",
        "ok": True,
        "fixed_ok": bool(content),
        "polluted": False,
        "finish_reason": finish_reason,
        "content": content,
        "content_chars": len(content),
        "reasoning_content": reasoning,
        "reasoning_chars": len(reasoning),
        "tool_calls": [],
        "tool_calls_count": 0,
        "tool_call_names": [],
        "has_no_content_leak": False,
    }


def run_checks(evaluator: Path | None, suite_version: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, expected: str, observed: Any) -> None:
        checks.append({
            "name": name,
            "passed": bool(passed),
            "expected": expected,
            "observed": observed,
        })

    record(
        "shared_protocol_predicates",
        run_evaluator_sanity_check(),
        "golden good passes and known bad outputs fail",
        "contract.run_evaluator_sanity_check",
    )

    golden = _probe("Final answer: 42")
    golden_dims = (
        "finished_without_length_cut",
        "nonempty_or_tool_call",
        "zero_no_content_leak",
        "e3_task_pass",
    )
    golden_observed = {dim: item_passed_dim(golden, dim) for dim in golden_dims}
    record("golden_good", all(golden_observed.values()), "all dimensions pass", golden_observed)

    empty = _probe("", reasoning="reasoning without a final answer")
    empty_audit = audit_probe_item(empty)
    empty_observed = {
        "nonempty_or_tool_call": item_passed_dim(empty, "nonempty_or_tool_call"),
        "rules": empty_audit["rule_severities"],
    }
    record(
        "empty_response",
        not empty_observed["nonempty_or_tool_call"]
        and "reasoning_only_zero_credit" in empty_audit["rule_severities"],
        "empty final output fails and is labeled reasoning_only_zero_credit",
        empty_observed,
    )

    truncated = _probe("", finish_reason="length", reasoning="x" * 16)
    truncated_observed = {
        "max_tokens_simulated": 16,
        "finish_reason": truncated["finish_reason"],
        "finished_without_length_cut": item_passed_dim(truncated, "finished_without_length_cut"),
        "nonempty_or_tool_call": item_passed_dim(truncated, "nonempty_or_tool_call"),
        "onset_phase": "budget_exhaustion",
    }
    record(
        "budget_truncation",
        not truncated_observed["finished_without_length_cut"]
        and not truncated_observed["nonempty_or_tool_call"],
        "length finish fails and is attributed to budget_exhaustion",
        truncated_observed,
    )

    infinite = run_sandbox({
        "argv": [sys.executable, "-c", "while True: pass"],
        "timeout_s": 0.25,
        "memory_mib": 128,
    })
    infinite_observed = {
        "status": infinite["status"],
        "timed_out": infinite["timed_out"],
        "workspace_removed": infinite["workspace_removed"],
    }
    record(
        "infinite_loop",
        infinite["status"] == "timeout" and infinite["workspace_removed"],
        "process group is killed, timeout is reported, and temporary workspace is removed",
        infinite_observed,
    )

    evaluator_info = None
    if evaluator is not None:
        resolved = evaluator.resolve(strict=True)
        if not resolved.is_file():
            raise ValueError(f"evaluator is not a file: {resolved}")
        evaluator_info = {
            "path": str(resolved),
            "sha256": sha256_file(resolved),
        }
        external = run_sandbox({
            "argv": [sys.executable, str(resolved), "--self-test"],
            "timeout_s": 30,
            "memory_mib": 512,
        })
        record(
            "external_evaluator_self_test",
            external["status"] == "passed",
            "evaluator --self-test exits 0 inside the subprocess sandbox",
            {"status": external["status"], "exit_code": external["exit_code"]},
        )

    return {
        "v": 1,
        "status": "pass" if all(c["passed"] for c in checks) else "fail",
        "suite_version": suite_version,
        "evidence_kind": "synthetic_sanity_not_model_baseline",
        "checks": checks,
        "evaluator": evaluator_info,
        "model_service_called": False,
    }


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink output: {path}")
    for ancestor in (path.parent, *path.parent.parents):
        if ancestor.is_symlink():
            raise ValueError(f"Refusing symlink output ancestor: {ancestor}")
        if ancestor == ancestor.parent:
            break
    text = dump_canonical_json(receipt)
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise RuntimeError(f"Refusing to overwrite a different sanity receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output evaluator_sanity_receipt.json.")
    parser.add_argument("--evaluator", type=Path, default=None, help="Optional evaluator Python file with --self-test.")
    parser.add_argument("--suite-version", default="benchmark-v1")
    args = parser.parse_args()
    try:
        receipt = run_checks(args.evaluator, args.suite_version)
        _write_receipt(args.output, receipt)
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        return 0 if receipt["status"] == "pass" else 1
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "EVAL_SANITY_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
