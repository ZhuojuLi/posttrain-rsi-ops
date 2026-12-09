#!/usr/bin/env python3
"""Concise multi-node progress & health monitor for ms-swift 4.5.2 Megatron SFT.

Parses structured `logging.jsonl` and computes true steady-state s/step over the
most recent steps (excluding Step 1 Triton/JIT warmup) alongside per-node VRAM,
GPU utilization, saved checkpoints (HF + mcore), and automatic red-line alerts.
"""
import argparse
import concurrent.futures
import glob
import json
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path


def _parse_hms(s: str) -> float | None:
    if not s:
        return None
    total = 0.0
    matched = False
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([dhms])", str(s)):
        matched = True
        v = float(val)
        total += v * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
    return total if matched else None


def parse_nodes(spec: str, job_prefix: str) -> list[dict]:
    nodes = []
    for rank, item in enumerate(x.strip() for x in spec.split(",") if x.strip()):
        parts = item.split(":")
        if len(parts) < 2:
            raise ValueError(f"Expected label:ssh_target[:stage_desc], got {item!r}")
        label = parts[0]
        ssh_target = parts[1]
        stage = parts[2] if len(parts) >= 3 else f"Rank{rank}"
        nodes.append(dict(label=label, ssh=ssh_target, stage=stage, name=f"{job_prefix}-r{rank}"))
    return nodes


def check_node(node: dict) -> dict:
    cmd = (
        f"docker ps -a --filter name=^{node['name']}$ --format '{{{{.Status}}}}'; echo '---'; "
        "nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits"
    )
    cp = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", node["ssh"], cmd],
        capture_output=True,
        text=True,
        timeout=25,
    )
    if cp.returncode != 0:
        return dict(**node, ok=False, status=f"SSH_ERR: {cp.stderr.strip()}", min_mem_gib=0.0, max_mem_gib=0.0, avg_util=0.0, max_temp=0)
    parts = cp.stdout.split("---")
    cstatus = parts[0].strip() or "MISSING"
    mems, utils, temps = [], [], []
    if len(parts) > 1:
        for line in parts[1].strip().splitlines():
            cols = [c.strip() for c in line.split(",")]
            if len(cols) == 3 and cols[0].isdigit():
                mems.append(int(cols[0]) / 1024.0)
                utils.append(int(cols[1]))
                temps.append(int(cols[2]))
    return dict(
        **node,
        ok=cstatus.startswith("Up"),
        status=cstatus,
        min_mem_gib=min(mems) if mems else 0.0,
        max_mem_gib=max(mems) if mems else 0.0,
        avg_util=(sum(utils) / len(utils)) if utils else 0.0,
        max_temp=max(temps) if temps else 0,
    )


def parse_logs(root: Path, nodes: list[dict]) -> dict:
    rank0_log = root / "metrics" / f"train_{nodes[0]['label']}.log"
    if not rank0_log.exists():
        return dict(phase="NO_LOG", alerts=[f"{rank0_log.name} missing"])
    text = rank0_log.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    alerts = []

    for n in nodes:
        lp = root / "metrics" / f"train_{n['label']}.log"
        if lp.exists():
            tail = lp.read_text(encoding="utf-8", errors="replace")[-16000:]
            for pat in ("OutOfMemoryError", "CUDA out of memory", "Traceback (most recent call last)", "SIGKILL", "SIGTERM"):
                if pat in tail:
                    alerts.append(f"{n['label']}: {pat}")

    run_dirs = sorted(glob.glob(str(root / "checkpoints" / "v*")))
    run_dir = Path(run_dirs[-1]) if run_dirs else None
    jsonl_train, jsonl_eval = [], []
    if run_dir and (run_dir / "logging.jsonl").exists():
        for ln in (run_dir / "logging.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            if any(k.startswith("eval") for k in rec):
                jsonl_eval.append(rec)
            else:
                jsonl_train.append(rec)

    started_epoch = "The training of Epoch 0 starts" in text
    phase = "TRAINING" if (jsonl_train or started_epoch) else "PREPROCESSING_OR_INIT"
    last_rec = jsonl_train[-1] if jsonl_train else None
    step_cur = step_max = None
    s_per_step = None
    eta_str = None
    if last_rec:
        gs = str(last_rec.get("iteration") or last_rec.get("global_step/max_steps") or "")
        if "/" in gs:
            a, b = gs.split("/", 1)
            if a.isdigit() and b.isdigit():
                step_cur, step_max = int(a), int(b)
        if len(jsonl_train) >= 3:
            win = [r for r in jsonl_train[-11:] if not str(r.get("iteration", "")).startswith("1/")]
            if len(win) >= 2:
                t0 = _parse_hms(win[0].get("elapsed_time"))
                t1 = _parse_hms(win[-1].get("elapsed_time"))
                i0 = int(str(win[0].get("iteration", "0/0")).split("/")[0])
                i1 = int(str(win[-1].get("iteration", "0/0")).split("/")[0])
                if t0 is not None and t1 is not None and i1 > i0 and t1 > t0:
                    s_per_step = (t1 - t0) / (i1 - i0)
        if s_per_step is None and last_rec.get("train_speed(s/it)"):
            s_per_step = float(last_rec["train_speed(s/it)"])
        if isinstance(last_rec.get("loss"), (int, float)) and not (last_rec["loss"] == last_rec["loss"]):
            alerts.append("NaN loss detected!")
    if s_per_step and s_per_step > 0 and step_cur is not None and step_max is not None:
        rem_s = (step_max - step_cur) * s_per_step
        eta_dt = datetime.now() + timedelta(seconds=rem_s)
        eta_str = f"{rem_s/3600:.1f}h (ETA {eta_dt.strftime('%m-%d %H:%M')})"

    ckpts = []
    if run_dir:
        for p in sorted(run_dir.glob("checkpoint-*"), key=lambda x: x.stat().st_mtime):
            ckpts.append(f"{p.name}(hf={'yes' if list(p.glob('*.safetensors')) else 'no'})")

    tail_nonempty = [ln.strip() for ln in lines[-30:] if ln.strip()]
    return dict(
        phase=phase,
        step_cur=step_cur,
        step_max=step_max,
        s_per_step=s_per_step,
        eta_str=eta_str,
        last_step=json.dumps(last_rec, ensure_ascii=False) if last_rec else None,
        last_eval=json.dumps(jsonl_eval[-1], ensure_ascii=False) if jsonl_eval else None,
        ckpts=ckpts,
        tail=tail_nonempty[-6:],
        alerts=alerts,
    )


def main():
    ap = argparse.ArgumentParser(description="Multi-node Megatron-SWIFT progress and red-line monitor.")
    ap.add_argument("--root", required=True, help="Shared job root containing checkpoints/ and metrics/.")
    ap.add_argument("--job-prefix", required=True, help="Container name prefix used by launch_cluster_template.py.")
    ap.add_argument("--nodes", required=True, help="Comma-separated label:ssh_target[:stage_desc] specs.")
    ap.add_argument("--vram-redline", type=float, default=72.0, help="VRAM alert threshold in GiB (default: 72.0).")
    ap.add_argument("--step-redline", type=float, default=215.0, help="Steady s/step alert threshold (default: 215.0).")
    args = ap.parse_args()

    nodes = parse_nodes(args.nodes, args.job_prefix)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"=== Megatron-SWIFT Monitor ({args.job_prefix}) @ {now} ===")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(nodes)) as ex:
        nstats = list(ex.map(check_node, nodes))

    alerts = []
    for s in nstats:
        flag = "OK" if s["ok"] else "ALERT"
        if not s["ok"]:
            alerts.append(f"{s['label']} container not Up: {s['status']}")
        if s["max_mem_gib"] >= args.vram_redline:
            alerts.append(f"{s['label']} VRAM {s['max_mem_gib']:.1f} GiB >= {args.vram_redline:.1f} GiB red line")
        print(
            f"  {s['label']} [{s['stage']}]: {flag} ({s['status']}) | "
            f"VRAM {s['min_mem_gib']:.1f}-{s['max_mem_gib']:.1f} GiB | "
            f"Util {s['avg_util']:.0f}% | MaxTemp {s['max_temp']}C"
        )

    log = parse_logs(Path(args.root), nodes)
    alerts.extend(log["alerts"])
    if log.get("s_per_step") and log["s_per_step"] > args.step_redline:
        alerts.append(f"Steady s/step={log['s_per_step']:.1f}s > {args.step_redline:.1f}s threshold")

    print(f"Phase: {log['phase']}")
    if log.get("step_cur") is not None:
        sps = f"{log['s_per_step']:.1f}s/step" if log.get("s_per_step") else "?"
        pct = 100.0 * log["step_cur"] / max(1, log["step_max"])
        print(f"Progress: step {log['step_cur']}/{log['step_max']} ({pct:.1f}%) | {sps} | Remaining: {log.get('eta_str', '?')}")
        print(f"Latest metric: {log['last_step']}")
    else:
        print("Log tail (rank 0):")
        for ln in log.get("tail", []):
            print("  ", ln[:200])
    if log.get("last_eval"):
        print(f"Latest eval: {log['last_eval']}")
    print(f"Checkpoints: {log.get('ckpts') or 'none yet'}")
    print(f"ALERTS: {alerts if alerts else 'NONE'}")


if __name__ == "__main__":
    main()
