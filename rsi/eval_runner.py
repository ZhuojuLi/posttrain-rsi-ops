#!/usr/bin/env python3
"""Automated Post-Train Eval Rollout Orchestrator (posttrain-rsi-ops RSI v1.1).

Lifecycle for evaluating 1+ checkpoints (Base / Champion / Candidate) apples-to-apples:
  1. Redline & GPU Preflight: enforces config.json forbidden_hosts, reads D/train reserved_gpus,
     queries live nvidia-smi to allocate strictly idle GPUs (<512 MiB used); returns
     exit code 4 (`blocked_on_gpu`) if insufficient idle GPUs exist.
  2. Parity Contract Lock: verifies every checkpoint's weights & tokenizer (via blue/registry),
     hashes chat_template.jinja, and pins one identical serving contract (host, gpu_model,
     vLLM image, tp_size, serve_args, seed) across all arms so environment confounding is
     impossible.
  3. Ephemeral Serving + Pluggable Suite Adapters: starts isolated named vLLM containers
     (`--pull never`, `eval-runner-<arm>-<port>-<owner>`), opens SSH tunnels when remote,
     waits for `/v1/models`, runs `--profile fast` (5-suite: Protocol/VL/Three.js/Blender/MF20)
     or `--profile full` (+ optional extra adapters), and stamps `effective_serving_config`
     into `eval_report.json`.
  4. Guaranteed Teardown: `try/finally` removes ONLY containers created by this run, closes
     SSH tunnels, verifies GPU VRAM returned to idle, and writes `gpu_release_receipt.json`.

CLI Contract (matches rsi/registry.py, rsi/sandbox.py, rsi/data_qa_harness.py):
  - Supports `--request <req.json> --output <eval_run_receipt.json>` OR direct flags.
  - Refuses symlinks on output/work paths; refuses overwriting a differing receipt.
  - Stdout emits ONE machine-readable canonical JSON receipt.
  - Exit codes: 0=ok, 2=failed/invalid, 3=incomplete, 4=blocked_on_gpu, 5=timeout.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from blue import inspect_checkpoint_integrity  # noqa: E402
from contract import dump_canonical_json, load_rsi_config, sha256_file  # noqa: E402
from data_qa_tools import reject_symlink_chain, sanitize_obj_for_receipt  # noqa: E402

DEFAULT_VLLM_IMAGE = os.environ.get("POSTTRAIN_VLLM_IMAGE", "vllm/vllm-openai:v0.11.0")
DEFAULT_CHAT_TEMPLATE = os.environ.get("POSTTRAIN_CHAT_TEMPLATE", "")
DEFAULT_EVAL_5SUITE_SCRIPT = Path(
    os.environ.get("POSTTRAIN_EVAL_SUITE_SCRIPT", str(REPO_ROOT / "scripts" / "eval_suite_adapter.py"))
)
DEFAULT_E3_SCRIPT = Path(
    os.environ.get("POSTTRAIN_E3_SCRIPT", str(REPO_ROOT / "scripts" / "eval_e3_adapter.py"))
)
DEFAULT_DOCKER_VOLUME = os.environ.get("POSTTRAIN_DOCKER_VOLUME", "./runtime:/workspace:ro")
SSH_BASE = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15"]
_ARM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


def _load_rsi_config() -> dict[str, Any]:
    return load_rsi_config()


def _write_immutable_receipt(path: Path, receipt: dict[str, Any]) -> None:
    reject_symlink_chain(path)
    text = dump_canonical_json(sanitize_obj_for_receipt(receipt))
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise RuntimeError(f"Refusing to overwrite a different receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, data: Any) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(dump_canonical_json(sanitize_obj_for_receipt(data)), encoding="utf-8")
    os.replace(tmp, path)


def _validate_arm_name(name: str) -> str:
    if not _ARM_NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid arm name {name!r}; must match {_ARM_NAME_RE.pattern}")
    return name


def _check_host_allowed(host: str, cfg: dict[str, Any]) -> None:
    forbidden = {str(h).strip().lower() for h in (cfg.get("redlines", {}).get("forbidden_hosts") or [])}
    h_low = host.strip().lower()
    if not h_low or h_low in forbidden or any(h_low.startswith(f + ".") for f in forbidden):
        raise ValueError(f"Host {host!r} is forbidden by rsi/config.json redlines ({sorted(forbidden)})")


def _collect_reserved_gpus(host: str, cfg: dict[str, Any]) -> set[int]:
    """Read D/train/runs/*/status.json to avoid touching any GPU reserved for training."""
    reserved: set[int] = set()
    train_runs = Path(cfg.get("paths", {}).get("train_runs") or "")
    if not train_runs.is_dir():
        return reserved
    for sp in train_runs.glob("*/status.json"):
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        phase = str(st.get("phase") or "").lower()
        if phase in ("completed", "stopped", "archived", "finished"):
            continue
        nodes = [str(n).lower() for n in (st.get("nodes") or [])]
        if host.lower() in nodes or any(host.lower() in str(g).lower() for g in (st.get("reserved_gpus") or [])):
            for g in st.get("reserved_gpus") or []:
                if isinstance(g, int):
                    reserved.add(g)
                elif isinstance(g, str):
                    if ":" in g:
                        gh, gid = g.split(":", 1)
                        if gh.strip().lower() == host.lower() and gid.strip().isdigit():
                            reserved.add(int(gid.strip()))
                    elif g.strip().isdigit():
                        reserved.add(int(g.strip()))
    return reserved


def _run_host_cmd(host: str, cmd: str, *, timeout: int = 90) -> subprocess.CompletedProcess[str]:
    if host in ("localhost", "127.0.0.1", "local"):
        return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
    return subprocess.run([*SSH_BASE, host, cmd], capture_output=True, text=True, timeout=timeout)


def query_host_gpus(host: str) -> list[dict[str, Any]]:
    """Query live GPU index, name, and VRAM usage (MiB) on target host."""
    cp = _run_host_cmd(
        host,
        "nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader,nounits",
        timeout=30,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed on {host}: {cp.stderr.strip()[:240]}")
    gpus: list[dict[str, Any]] = []
    for ln in cp.stdout.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "memory_used_mib": int(float(parts[2])),
                "memory_total_mib": int(float(parts[3])),
            })
    return gpus


def select_idle_gpus(
    *,
    gpus: list[dict[str, Any]],
    reserved: set[int],
    requested_cards: list[int] | None,
    needed: int,
    idle_vram_threshold_mib: int = 512,
) -> tuple[list[int], str]:
    """Select `needed` verified idle GPUs, refusing reserved or busy devices."""
    by_idx = {g["index"]: g for g in gpus}
    if requested_cards is not None:
        if len(requested_cards) < needed:
            raise ValueError(f"requested_cards ({len(requested_cards)}) < needed ({needed})")
        candidates = requested_cards
    else:
        candidates = sorted(by_idx.keys())

    free: list[int] = []
    for idx in candidates:
        g = by_idx.get(idx)
        if g is None:
            continue
        if idx in reserved:
            continue
        if int(g["memory_used_mib"]) < idle_vram_threshold_mib:
            free.append(idx)
    if len(free) < needed:
        return [], f"only {len(free)} idle unreserved GPUs available ({free}), need {needed} (reserved={sorted(reserved)})"
    chosen = free[:needed]
    gpu_model = by_idx[chosen[0]]["name"]
    return chosen, gpu_model


def _inspect_model_dir(model_path: Path) -> dict[str, Any]:
    """Verify HF weights & tokenizer readiness without copying weights."""
    if not model_path.is_dir():
        raise ValueError(f"Model path does not exist or is not a directory: {model_path}")
    cfg_p = model_path / "config.json"
    tok_cfg = model_path / "tokenizer_config.json"
    if not cfg_p.is_file() or cfg_p.stat().st_size == 0:
        raise ValueError(f"Missing config.json in {model_path}")
    if not tok_cfg.is_file() or tok_cfg.stat().st_size == 0:
        raise ValueError(f"Missing tokenizer_config.json in {model_path}")
    integrity = inspect_checkpoint_integrity(model_path)
    if not integrity.get("shards_ok"):
        raise ValueError(f"Incomplete safetensors shards in {model_path}: {integrity.get('reason')}")
    return {
        "model_path": str(model_path),
        "integrity": integrity,
        "has_chat_template": (model_path / "chat_template.jinja").is_file(),
    }


def build_serving_contract(
    *,
    host: str,
    gpu_model: str,
    vllm_image: str,
    tp_size: int,
    max_model_len: int,
    gpu_memory_utilization: float,
    chat_template: str,
    reasoning_parser: str,
    tool_call_parser: str,
    seed: int,
    extra_serve_args: list[str],
) -> dict[str, Any]:
    tmpl_sha: str | None = None
    tp = Path(chat_template) if chat_template else None
    if tp and tp.is_file():
        tmpl_sha = sha256_file(tp)
    contract_body = {
        "host": host,
        "gpu_model": gpu_model,
        "vllm_image": vllm_image,
        "dtype": "bfloat16",
        "tp_size": tp_size,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_memory_utilization,
        "chat_template": chat_template,
        "chat_template_sha256": tmpl_sha,
        "reasoning_parser": reasoning_parser,
        "tool_call_parser": tool_call_parser,
        "mamba_cache_mode": "align",
        "seed": seed,
        "extra_serve_args": list(extra_serve_args),
    }
    contract_sha = hashlib.sha256(dump_canonical_json(contract_body).encode("utf-8")).hexdigest()
    return {**contract_body, "serving_contract_sha256": contract_sha}


def _find_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_vllm_container(
    *,
    host: str,
    arm: str,
    model_path: str,
    cards: list[int],
    rport: int,
    contract: dict[str, Any],
    owner_tag: str | None = None,
) -> str:
    safe_owner = re.sub(r"[^A-Za-z0-9._-]+", "-", (owner_tag or os.environ.get("POSTTRAIN_OWNER_TAG") or "rsi")).strip("-") or "rsi"
    cname = f"eval-runner-{arm}-{rport}-{safe_owner}"
    cards_csv = ",".join(str(c) for c in cards)
    served = f"eval-{arm}"
    tmpl_flag = f"--chat-template {shlex.quote(contract['chat_template'])} " if contract.get("chat_template") else ""
    extra_s = " ".join(shlex.quote(a) for a in (contract.get("extra_serve_args") or []))
    vol_spec = str(contract.get("docker_volume") or DEFAULT_DOCKER_VOLUME)
    vol_flag = f"-v {shlex.quote(vol_spec)} " if vol_spec else ""
    cmd = (
        f"docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true; "
        f"docker run -d --pull never --name {shlex.quote(cname)} "
        f"--gpus '\"device={cards_csv}\"' --shm-size 16g -p 127.0.0.1:{rport}:8000 "
        f"-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e NCCL_NVLS_ENABLE=0 -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 "
        f"{vol_flag}"
        f"{shlex.quote(contract['vllm_image'])} "
        f"{shlex.quote(model_path)} --served-model-name {shlex.quote(served)} "
        f"--dtype bfloat16 --tensor-parallel-size {int(contract['tp_size'])} "
        f"--max-model-len {int(contract['max_model_len'])} "
        f"--gpu-memory-utilization {float(contract['gpu_memory_utilization'])} "
        f"--enable-chunked-prefill --enable-prefix-caching --mamba-cache-mode align "
        f"--reasoning-parser {shlex.quote(contract['reasoning_parser'])} "
        f"--enable-auto-tool-choice --tool-call-parser {shlex.quote(contract['tool_call_parser'])} "
        f"{tmpl_flag}--trust-remote-code --seed {int(contract['seed'])} {extra_s}"
    )
    cp = _run_host_cmd(host, cmd, timeout=90)
    if cp.returncode != 0:
        raise RuntimeError(f"Failed to launch {cname} on {host}: {cp.stderr.strip()[:400]}")
    return cname


def _wait_vllm_ready(host: str, cname: str, rport: int, served: str, max_wait_s: int = 720) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        cp = _run_host_cmd(
            host,
            f"curl -fsS --max-time 3 http://127.0.0.1:{rport}/v1/models 2>/dev/null || "
            f"(docker ps -q --filter name=^{shlex.quote(cname)}$ | grep -q . || echo CONTAINER_DEAD)",
            timeout=20,
        )
        out = cp.stdout.strip()
        if "data" in out and served in out:
            return round(time.monotonic() - t0, 2)
        if "CONTAINER_DEAD" in out:
            logs = _run_host_cmd(host, f"docker logs --tail 60 {shlex.quote(cname)}", timeout=20)
            raise RuntimeError(f"{cname} exited during startup:\n{(logs.stdout + logs.stderr)[-1200:]}")
        time.sleep(5)
    raise TimeoutError(f"{cname} did not become ready within {max_wait_s}s")


def _cleanup_containers_and_verify_vram(
    *,
    host: str,
    containers: list[str],
    tunnels: list[subprocess.Popen[str]],
    allocated_cards: list[int],
) -> dict[str, Any]:
    for t in tunnels:
        try:
            t.terminate()
            t.wait(timeout=5)
        except Exception:
            try:
                t.kill()
            except Exception:
                pass
    removed: list[str] = []
    for cname in containers:
        _run_host_cmd(host, f"docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true", timeout=30)
        removed.append(cname)
    vram_after: dict[int, int] = {}
    all_idle = False
    if allocated_cards:
        time.sleep(2)
        try:
            gpus = query_host_gpus(host)
            by_idx = {g["index"]: g["memory_used_mib"] for g in gpus}
            vram_after = {c: by_idx.get(c, -1) for c in allocated_cards}
            all_idle = all(0 <= m < 512 for m in vram_after.values())
        except Exception:
            all_idle = False
    else:
        all_idle = True
    return {
        "v": 1,
        "cleaned_at": datetime.now(timezone.utc).isoformat(),
        "host": host,
        "containers_removed": removed,
        "allocated_cards": allocated_cards,
        "vram_after_mib": {str(k): v for k, v in vram_after.items()},
        "all_cards_idle_lt_512mib": all_idle,
    }


def _parse_arm_specs(raw_specs: list[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in raw_specs:
        if "=" not in item:
            raise ValueError(f"Invalid --arm spec {item!r}; expected <arm_name>=<model_path>")
        arm, path = item.split("=", 1)
        arm = _validate_arm_name(arm.strip())
        if arm in seen:
            raise ValueError(f"Duplicate arm name: {arm!r}")
        seen.add(arm)
        parsed.append((arm, path.strip()))
    if not parsed:
        raise ValueError("At least one --arm <name>=<model_path> is required")
    return parsed


def run_eval_orchestrator(
    *,
    arms: list[tuple[str, str]],
    out_dir: Path,
    receipt_output: Path | None = None,
    host: str = "gpu-node-01",
    tp_size: int = 2,
    requested_cards: list[int] | None = None,
    profile: str = "fast",
    vllm_image: str = DEFAULT_VLLM_IMAGE,
    chat_template: str = DEFAULT_CHAT_TEMPLATE,
    max_model_len: int = 131072,
    gpu_memory_utilization: float = 0.88,
    reasoning_parser: str = "qwen3",
    tool_call_parser: str = "qwen3_coder",
    seed: int = 42,
    extra_serve_args: list[str] | None = None,
    eval_script: Path = DEFAULT_EVAL_5SUITE_SCRIPT,
    no_mf20: bool = False,
    resume: bool = False,
    dry_run: bool = False,
    eval_timeout_s: int = 5400,
    base_url_overrides: dict[str, str] | None = None,
    skip_model_dir_check: bool = False,
) -> tuple[dict[str, Any], int]:
    t0 = time.monotonic()
    cfg = _load_rsi_config()
    reject_symlink_chain(out_dir)
    if receipt_output is not None:
        reject_symlink_chain(receipt_output)
    _check_host_allowed(host, cfg)
    if tp_size < 1 or tp_size > 8:
        raise ValueError(f"tp_size must be in [1, 8], got {tp_size}")
    if profile not in ("fast", "full"):
        raise ValueError(f"Unsupported profile {profile!r}; expected fast or full")

    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "eval_report.json"

    # Verify all model directories up front (zero weights copied)
    model_checks: dict[str, Any] = {}
    if not skip_model_dir_check:
        for arm, mpath in arms:
            model_checks[arm] = _inspect_model_dir(Path(mpath))

    # Determine which arms still need evaluation when --resume is set
    existing_report: dict[str, Any] = {"arms": {}}
    if resume and report_path.is_file():
        try:
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("arms"), dict):
                existing_report = loaded
        except Exception:
            existing_report = {"arms": {}}

    use_live_endpoints = bool(base_url_overrides)
    gpu_model = "external_endpoint" if use_live_endpoints else ("dry_run_gpu" if dry_run else "unknown")
    allocated_cards: list[int] = []

    if not dry_run and not use_live_endpoints:
        reserved = _collect_reserved_gpus(host, cfg)
        gpus = query_host_gpus(host)
        max_parallel_arms = max(1, len(gpus) // tp_size)
        needed_cards = min(len(arms), max_parallel_arms) * tp_size
        chosen, gpu_info = select_idle_gpus(
            gpus=gpus,
            reserved=reserved,
            requested_cards=requested_cards,
            needed=needed_cards,
        )
        if not chosen:
            blocked_rcpt = sanitize_obj_for_receipt({
                "v": 1,
                "schema": "eval-run-receipt-v1",
                "checked_at": datetime.now(timezone.utc).isoformat(),
                "status": "blocked_on_gpu",
                "exit_code": 4,
                "host": host,
                "reason": gpu_info,
                "arms_requested": [a for a, _ in arms],
                "elapsed_s": round(time.monotonic() - t0, 2),
            })
            if receipt_output is not None:
                _write_immutable_receipt(receipt_output, blocked_rcpt)
            return blocked_rcpt, 4
        allocated_cards = chosen
        gpu_model = gpu_info

    contract = build_serving_contract(
        host=host,
        gpu_model=gpu_model,
        vllm_image=vllm_image,
        tp_size=tp_size,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        chat_template=chat_template,
        reasoning_parser=reasoning_parser,
        tool_call_parser=tool_call_parser,
        seed=seed,
        extra_serve_args=extra_serve_args or [],
    )
    _atomic_write_json(out_dir / "effective_serving_config.json", contract)

    todo_arms: list[tuple[str, str]] = []
    reused_arms: list[str] = []
    for arm, mpath in arms:
        prev = (existing_report.get("arms") or {}).get(arm)
        prev_sha = ((prev or {}).get("effective_serving_config") or {}).get("serving_contract_sha256")
        if resume and isinstance(prev, dict) and prev_sha == contract["serving_contract_sha256"]:
            reused_arms.append(arm)
        else:
            todo_arms.append((arm, mpath))

    if dry_run:
        dry_rcpt = sanitize_obj_for_receipt({
            "v": 1,
            "schema": "eval-run-receipt-v1",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "status": "dry_run_ok",
            "exit_code": 0,
            "host": host,
            "profile": profile,
            "arms_requested": [a for a, _ in arms],
            "arms_todo": [a for a, _ in todo_arms],
            "arms_reused": reused_arms,
            "eval_script": str(eval_script),
            "effective_serving_config": contract,
            "elapsed_s": round(time.monotonic() - t0, 2),
        })
        if receipt_output is not None:
            _write_immutable_receipt(receipt_output, dry_rcpt)
        return dry_rcpt, 0

    if not eval_script.is_file():
        raise FileNotFoundError(f"Eval adapter script not found: {eval_script}")

    # Run todo arms in waves fitting allocated_cards (or all at once for external_endpoint)
    wave_size = len(todo_arms) if use_live_endpoints else max(1, len(allocated_cards) // tp_size)
    release_receipts: list[dict[str, Any]] = []
    timed_out_flag = False
    eval_failed_reason: str | None = None

    for w_start in range(0, len(todo_arms), max(1, wave_size)):
        wave = todo_arms[w_start : w_start + max(1, wave_size)]
        containers: list[str] = []
        tunnels: list[subprocess.Popen[str]] = []
        wave_cards: list[int] = []
        arm_specs_cli: list[str] = []

        try:
            for idx, (arm, mpath) in enumerate(wave):
                served = f"eval-{arm}"
                if use_live_endpoints:
                    url = (base_url_overrides or {}).get(arm)
                    if not url:
                        raise ValueError(f"Missing base_url_override for arm {arm!r}")
                    arm_specs_cli.append(f"{arm}:{url}:{served}")
                else:
                    cards = allocated_cards[idx * tp_size : (idx + 1) * tp_size]
                    wave_cards.extend(cards)
                    rport = 18100 + idx
                    cname = _launch_vllm_container(
                        host=host,
                        arm=arm,
                        model_path=mpath,
                        cards=cards,
                        rport=rport,
                        contract=contract,
                    )
                    containers.append(cname)
                    _wait_vllm_ready(host, cname, rport, served)
                    if host in ("localhost", "127.0.0.1", "local"):
                        url = f"http://127.0.0.1:{rport}/v1"
                    else:
                        lport = _find_free_local_port()
                        tproc = subprocess.Popen(
                            [*SSH_BASE, "-N", "-L", f"127.0.0.1:{lport}:127.0.0.1:{rport}", host],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            text=True,
                        )
                        tunnels.append(tproc)
                        time.sleep(1.0)
                        url = f"http://127.0.0.1:{lport}/v1"
                    arm_specs_cli.append(f"{arm}:{url}:{served}")

            cmd = [sys.executable, str(eval_script), "--out-dir", str(out_dir)]
            for spec in arm_specs_cli:
                cmd.extend(["--arm-spec", spec])
            if report_path.is_file():
                cmd.extend(["--merge-into", str(report_path)])
            if no_mf20:
                cmd.append("--no-mf20")

            proc = subprocess.Popen(
                cmd,
                cwd=str(out_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                so, se = proc.communicate(timeout=eval_timeout_s)
                (out_dir / f"eval_wave_{w_start}.stdout.log").write_text(so or "", encoding="utf-8")
                if se:
                    (out_dir / f"eval_wave_{w_start}.stderr.log").write_text(se, encoding="utf-8")
                if proc.returncode != 0:
                    eval_failed_reason = f"eval_script exited rc={proc.returncode}"
            except subprocess.TimeoutExpired:
                timed_out_flag = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                eval_failed_reason = f"eval_script timed out after {eval_timeout_s}s"
        finally:
            if not use_live_endpoints:
                rel = _cleanup_containers_and_verify_vram(
                    host=host,
                    containers=containers,
                    tunnels=tunnels,
                    allocated_cards=wave_cards,
                )
                release_receipts.append(rel)
                _atomic_write_json(out_dir / "gpu_release_receipt.json", {"waves": release_receipts})
        if eval_failed_reason:
            break

    # Stamp effective_serving_config into every completed arm inside eval_report.json
    completed_arms: list[str] = []
    report_sha: str | None = None
    if report_path.is_file():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        arm_map = rep.get("arms") or {}
        model_by_arm = dict(arms)
        for arm_name, adoc in arm_map.items():
            if isinstance(adoc, dict):
                adoc.setdefault("effective_serving_config", {**contract, "model_path": model_by_arm.get(arm_name)})
        _atomic_write_json(report_path, rep)
        report_sha = sha256_file(report_path)
        completed_arms = sorted(a for a, _ in arms if a in arm_map)

    missing_arms = [a for a, _ in arms if a not in completed_arms]
    if timed_out_flag:
        status, exit_code = "timeout", 5
    elif eval_failed_reason:
        status, exit_code = "failed", 2
    elif missing_arms:
        status, exit_code = "incomplete", 3
    else:
        status, exit_code = "ok", 0

    receipt = sanitize_obj_for_receipt({
        "v": 1,
        "schema": "eval-run-receipt-v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "exit_code": exit_code,
        "host": host,
        "profile": profile,
        "arms_requested": [a for a, _ in arms],
        "arms_completed": completed_arms,
        "arms_reused": reused_arms,
        "missing_arms": missing_arms,
        "failure_reason": eval_failed_reason,
        "effective_serving_config": contract,
        "eval_report_path": str(report_path.resolve()) if report_path.is_file() else None,
        "eval_report_sha256": report_sha,
        "gpu_release_ok": all(r.get("all_cards_idle_lt_512mib") for r in release_receipts) if release_receipts else True,
        "elapsed_s": round(time.monotonic() - t0, 2),
    })
    final_rcpt = receipt_output or (out_dir / "eval_run_receipt.json")
    _write_immutable_receipt(final_rcpt, receipt)
    return receipt, exit_code


def run_self_test() -> dict[str, Any]:
    """0-GPU offline self-test verifying forbidden host block, GPU selection, parity contract, and mock eval run."""
    checks: list[dict[str, Any]] = []
    cfg = _load_rsi_config()

    # 1. Dynamic forbidden_hosts guard works and gpu-node-02 is allowed when not in forbidden_hosts
    _check_host_allowed("gpu-node-02", cfg)
    blocked_custom = False
    try:
        _check_host_allowed("gpu-node-forbidden", {"redlines": {"forbidden_hosts": ["gpu-node-forbidden"]}})
    except ValueError:
        blocked_custom = True
    checks.append({"name": "dynamic_forbidden_hosts_guard", "passed": blocked_custom})

    # 2. GPU selection skips reserved and busy GPUs
    fake_gpus = [
        {"index": 0, "name": "H100", "memory_used_mib": 65000, "memory_total_mib": 81559},
        {"index": 1, "name": "H100", "memory_used_mib": 0, "memory_total_mib": 81559},
        {"index": 2, "name": "H100", "memory_used_mib": 0, "memory_total_mib": 81559},
        {"index": 3, "name": "H100", "memory_used_mib": 0, "memory_total_mib": 81559},
    ]
    chosen, gname = select_idle_gpus(gpus=fake_gpus, reserved={1}, requested_cards=None, needed=2)
    checks.append({"name": "gpu_select_skips_reserved_and_busy", "passed": chosen == [2, 3] and gname == "H100"})
    none_chosen, _ = select_idle_gpus(gpus=fake_gpus, reserved={1, 2}, requested_cards=None, needed=2)
    checks.append({"name": "gpu_select_blocks_when_insufficient", "passed": none_chosen == []})

    # 3. End-to-end mock run with external endpoint override + --resume + immutable receipt
    with tempfile.TemporaryDirectory(prefix="eval-runner-selftest-") as raw_tmp:
        tmp = Path(raw_tmp)
        mock_eval = tmp / "mock_eval.py"
        mock_eval.write_text(
            """import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--arm-spec", action="append", required=True)
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--merge-into", type=Path, default=None)
ap.add_argument("--no-mf20", action="store_true")
a = ap.parse_args()
rep = json.loads(a.merge_into.read_text()) if a.merge_into and a.merge_into.is_file() else {"arms": {}}
for spec in a.arm_spec:
    arm = spec.split(":", 1)[0]
    rep["arms"][arm] = {"arm": arm, "summary": {"protocol_ok": "8/8", "vl_ok": "3/3", "total_3d_ok": "7/10"}}
(a.out_dir / "eval_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
""",
            encoding="utf-8",
        )
        out_dir = tmp / "run_out"
        rcpt, rc = run_eval_orchestrator(
            arms=[("base", "/tmp/base"), ("cand", "/tmp/cand")],
            out_dir=out_dir,
            receipt_output=tmp / "eval_run_receipt.json",
            host="gpu-node-01",
            eval_script=mock_eval,
            chat_template="",
            base_url_overrides={"base": "http://127.0.0.1:18100/v1", "cand": "http://127.0.0.1:18101/v1"},
            skip_model_dir_check=True,
        )
        checks.append({
            "name": "mock_eval_end_to_end_and_contract_stamp",
            "passed": rc == 0 and rcpt["status"] == "ok" and bool(rcpt["eval_report_sha256"]) and len(rcpt["arms_completed"]) == 2,
        })
        # Resume skips already completed arms
        rcpt2, rc2 = run_eval_orchestrator(
            arms=[("base", "/tmp/base"), ("cand", "/tmp/cand")],
            out_dir=out_dir,
            receipt_output=tmp / "eval_run_receipt_resume.json",
            host="gpu-node-01",
            eval_script=mock_eval,
            chat_template="",
            resume=True,
            base_url_overrides={"base": "http://127.0.0.1:18100/v1", "cand": "http://127.0.0.1:18101/v1"},
            skip_model_dir_check=True,
        )
        checks.append({"name": "resume_reuses_same_contract_arms", "passed": rc2 == 0 and len(rcpt2["arms_reused"]) == 2})

    return {"v": 1, "status": "pass" if all(c["passed"] for c in checks) else "fail", "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", type=Path, default=None, help="JSON request object (posttrain-rsi-ops RSI spec).")
    ap.add_argument("--output", type=Path, default=None, help="Immutable canonical eval_run_receipt.json path.")
    ap.add_argument("--arm", action="append", default=[], help="<arm_name>=<model_path> (repeatable).")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--host", default=os.environ.get("POSTTRAIN_EVAL_HOST", "gpu-node-01"))
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--cards", default="", help="Optional comma-separated GPU indices on target host.")
    ap.add_argument("--profile", choices=["fast", "full"], default="fast")
    ap.add_argument("--vllm-image", default=DEFAULT_VLLM_IMAGE)
    ap.add_argument("--chat-template", default=DEFAULT_CHAT_TEMPLATE)
    ap.add_argument("--max-model-len", type=int, default=131072)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-script", type=Path, default=DEFAULT_EVAL_5SUITE_SCRIPT)
    ap.add_argument("--no-mf20", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--eval-timeout", type=int, default=5400)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = run_self_test()
            print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
            return 0 if res["status"] == "pass" else 1

        req: dict[str, Any] = {}
        if args.request is not None:
            parsed = json.loads(args.request.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("request must be a JSON object")
            req = parsed

        raw_arms = list(args.arm)
        if not raw_arms and isinstance(req.get("arms"), dict):
            raw_arms = [f"{k}={v}" for k, v in req["arms"].items()]
        elif not raw_arms and isinstance(req.get("arms"), list):
            raw_arms = [str(x) for x in req["arms"]]
        out_val = args.out_dir or (Path(req["out_dir"]) if req.get("out_dir") else None)
        if out_val is None:
            raise ValueError("out_dir is required (via --out-dir or --request)")
        arms = _parse_arm_specs(raw_arms)

        cards_raw = str(req.get("cards") or args.cards or "").strip()
        req_cards = [int(x.strip()) for x in cards_raw.split(",") if x.strip()] if cards_raw else None

        receipt, rc = run_eval_orchestrator(
            arms=arms,
            out_dir=out_val,
            receipt_output=args.output,
            host=str(req.get("host") or args.host),
            tp_size=int(req.get("tp") or args.tp),
            requested_cards=req_cards,
            profile=str(req.get("profile") or args.profile),
            vllm_image=str(req.get("vllm_image") or args.vllm_image),
            chat_template=str(req.get("chat_template") if "chat_template" in req else args.chat_template),
            max_model_len=int(req.get("max_model_len") or args.max_model_len),
            gpu_memory_utilization=float(req.get("gpu_memory_utilization") or args.gpu_memory_utilization),
            seed=int(req.get("seed") if "seed" in req else args.seed),
            eval_script=Path(req["eval_script"]) if req.get("eval_script") else args.eval_script,
            no_mf20=bool(req.get("no_mf20") or args.no_mf20),
            resume=bool(req.get("resume") or args.resume),
            dry_run=bool(req.get("dry_run") or args.dry_run),
            eval_timeout_s=int(req.get("eval_timeout") or args.eval_timeout),
            base_url_overrides=req.get("base_url_overrides"),
            skip_model_dir_check=bool(req.get("skip_model_dir_check")),
        )
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        return rc
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "EVAL_RUNNER_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
