#!/usr/bin/env python3
"""Initialize a standardized, self-describing SFT training run workspace (train-run-manifest-v1).

Creates ONE canonical directory layout so downstream agents (`train-ops`, `rsi-lead`,
`rsi/ckpt_selector.py`, `rsi/eval_runner.py`, `dashboard`) NEVER have to guess scattered
paths or confuse experiments:

    <train_workspace_root>/<run_id>/
      run_manifest.json    # Single source of truth (model, data sha256, paths, cluster, selection_policy)
      config/              # launch scripts, train_args.json, chat_template.jinja, data_manifest.json
      logs/                # rank0..N stdout logs + logging.jsonl
      tensorboard/         # native tfevents (optionally symlinked into tb-runs/<run_id> for live TB)
      checkpoints/         # checkpoint-<step>/ saves (intermediate saves are OOM-resume-only)
      selection/           # post-train TensorBoard ckpt selection artifacts (SELECTION.md, tb_selection.png, eval_request.json)

Zero third-party dependencies (Python 3.10+ stdlib only). Supports `--self-test`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RSI_DIR = REPO_ROOT / "rsi"
TRAIN_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(RSI_DIR), str(TRAIN_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from contract import dump_canonical_json, sha256_file  # noqa: E402
from data_qa_tools import reject_symlink_chain, sanitize_obj_for_receipt  # noqa: E402
from sync_train_status import load_config, upsert_registry_entry, validate_run_id  # noqa: E402

SCHEMA_VERSION = "train-run-manifest-v1"
DEFAULT_SWIFT_IMAGE = os.environ.get(
    "POSTTRAIN_SWIFT_IMAGE",
    "registry.example.com/posttrain/ms-swift:4.5.2",
)


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dump_canonical_json(sanitize_obj_for_receipt(doc))
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _safe_sha256_if_small_or_file(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    # Hash small config/template files eagerly; for multi-GB datasets callers pass explicit --train-sha256
    if p.stat().st_size <= 50 * 1024 * 1024:
        return sha256_file(p)
    return None


def init_train_run(
    *,
    run_id: str,
    title: str,
    base_model: str,
    runs_root: Path | None = None,
    public_alias: str | None = None,
    warm_start_from: str | None = None,
    model_type: str = "qwen3_5",
    template: str = "qwen3_thinking",
    chat_template_path: str | None = None,
    train_jsonl: str | None = None,
    train_sha256: str | None = None,
    val_jsonl: str | None = None,
    val_sha256: str | None = None,
    data_qa_receipt: str | None = None,
    leak_receipt: str | None = None,
    audit_receipt: str | None = None,
    nodes: list[str] | None = None,
    gpu_count: int | None = None,
    swift_image: str = DEFAULT_SWIFT_IMAGE,
    max_eval_candidates: int = 2,
    min_progress_frac: float = 0.25,
    register: bool = False,
    link_tb: bool = False,
    cfg_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validate_run_id(run_id)
    cfg = cfg_override or load_config()
    root = runs_root or Path(
        cfg.get("paths", {}).get("train_workspace_root") or (REPO_ROOT / "runtime" / "workspaces" / "runs")
    )
    run_dir = root / run_id
    reject_symlink_chain(run_dir)

    subdirs = {
        "config_dir": run_dir / "config",
        "logs_dir": run_dir / "logs",
        "tensorboard_dir": run_dir / "tensorboard",
        "checkpoints_dir": run_dir / "checkpoints",
        "selection_dir": run_dir / "selection",
    }
    for d in subdirs.values():
        d.mkdir(parents=True, exist_ok=True)

    ct_sha = _safe_sha256_if_small_or_file(chat_template_path)
    t_sha = train_sha256 or _safe_sha256_if_small_or_file(train_jsonl)
    v_sha = val_sha256 or _safe_sha256_if_small_or_file(val_jsonl)

    now_iso = datetime.now(timezone.utc).isoformat()
    manifest = sanitize_obj_for_receipt({
        "v": 1,
        "schema": SCHEMA_VERSION,
        "run_id": run_id,
        "public_alias": public_alias or run_id,
        "title": title,
        "created_at": now_iso,
        "layout": "standard_v1",
        "model": {
            "base_model": base_model,
            "warm_start_from": warm_start_from,
            "model_type": model_type,
            "template": template,
            "chat_template_path": chat_template_path,
            "chat_template_sha256": ct_sha,
        },
        "data": {
            "train_jsonl": train_jsonl,
            "train_sha256": t_sha,
            "val_jsonl": val_jsonl,
            "val_sha256": v_sha,
            "data_qa_receipt": data_qa_receipt,
            "leak_receipt": leak_receipt,
            "audit_receipt": audit_receipt,
        },
        "paths": {
            "run_dir": str(run_dir.resolve()),
            "config_dir": str(subdirs["config_dir"].resolve()),
            "logs_dir": str(subdirs["logs_dir"].resolve()),
            "tensorboard_dir": str(subdirs["tensorboard_dir"].resolve()),
            "checkpoints_dir": str(subdirs["checkpoints_dir"].resolve()),
            "selection_dir": str(subdirs["selection_dir"].resolve()),
            "logging_jsonl": str((subdirs["checkpoints_dir"] / "logging.jsonl").resolve()),
        },
        "cluster": {
            "nodes": list(nodes or []),
            "gpu_count": gpu_count,
            "swift_image": swift_image,
        },
        "selection_policy": {
            "trigger": "on_run_terminal",
            "intermediate_ckpts_purpose": "oom_resume_only",
            "max_eval_candidates": max(1, int(max_eval_candidates)),
            "min_progress_frac": float(min_progress_frac),
        },
        "swift_env_hints": {
            "OUTPUT_DIR": str(subdirs["checkpoints_dir"].resolve()),
            "LOGGING_DIR": str(subdirs["tensorboard_dir"].resolve()),
            "LOG_DIR": str(subdirs["logs_dir"].resolve()),
            "add_version": False,
        },
    })

    manifest_path = run_dir / "run_manifest.json"
    _atomic_write_json(manifest_path, manifest)

    # Also write a concise README inside the run directory so humans & agents see the layout immediately
    readme_text = (
        f"# Training Run: `{run_id}`\n\n"
        f"- **Title**: {title}\n"
        f"- **Base Model**: `{base_model}`\n"
        f"- **Source of Truth**: `run_manifest.json` (`{SCHEMA_VERSION}`)\n\n"
        "## Canonical Subdirectories\n"
        "- `config/` — launch scripts, `train_args.json`, `chat_template.jinja`, dataset manifests\n"
        "- `logs/` — rank0..N stdout/stderr logs\n"
        "- `tensorboard/` — native TensorBoard `tfevents` (`--logging_dir`)\n"
        "- `checkpoints/` — `checkpoint-<step>/` (`--output_dir`, pass `--add_version false` so no nested `v0-*` dir is created)\n"
        "- `selection/` — post-train TensorBoard ckpt selection (`SELECTION.md`, `tb_selection.png`, `ckpt_selection_receipt.json`, `eval_request.json`)\n"
    )
    readme_path = run_dir / "README.md"
    reject_symlink_chain(readme_path)
    readme_path.write_text(readme_text, encoding="utf-8")

    tb_link_path: str | None = None
    if link_tb:
        tb_root = Path(cfg.get("paths", {}).get("tensorboard_logdir") or "")
        if tb_root:
            tb_root.mkdir(parents=True, exist_ok=True)
            link_p = tb_root / run_id
            if not link_p.exists() and not link_p.is_symlink():
                link_p.symlink_to(subdirs["tensorboard_dir"].resolve(), target_is_directory=True)
            tb_link_path = str(link_p)

    registry_path: str | None = None
    train_run_manifest_copy: str | None = None
    if register:
        node_list = list(nodes or [])
        log_files = {
            f"rank{idx}_{n}": str((subdirs["logs_dir"] / f"train_{n}.log").resolve())
            for idx, n in enumerate(node_list)
        }
        entry = {
            "id": run_id,
            "public_alias": public_alias or run_id,
            "title": title,
            "run_dir": str(run_dir.resolve()),
            "run_manifest": str(manifest_path.resolve()),
            "ckpt_dir": str(subdirs["checkpoints_dir"].resolve()),
            "tb_dir": str(subdirs["tensorboard_dir"].resolve()),
            "selection_dir": str(subdirs["selection_dir"].resolve()),
            "warm_start_from": warm_start_from,
            "nodes": node_list,
            "gpu_count": gpu_count,
            "container_ids": [],
            "reserved_gpus": [],
            "log_files": log_files,
            "tags": ["standard_v1"],
            "notes": f"Standardized run workspace created at {run_dir.resolve()}.",
            "phase_override": None,
            "registered_at": now_iso,
        }
        reg_p = upsert_registry_entry(entry, cfg)
        registry_path = str(reg_p)
        # Mirror run_manifest.json into D/train/runs/<run_id>/run_manifest.json
        train_runs = Path(cfg["paths"]["train_runs"])
        mirror_p = train_runs / run_id / "run_manifest.json"
        _atomic_write_json(mirror_p, manifest)
        train_run_manifest_copy = str(mirror_p)

    return {
        "v": 1,
        "status": "TRAIN_RUN_INIT_OK",
        "run_id": run_id,
        "run_dir": str(run_dir.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "tb_link_path": tb_link_path,
        "registry_path": registry_path,
        "train_run_manifest_copy": train_run_manifest_copy,
        "paths": manifest["paths"],
        "swift_env_hints": manifest["swift_env_hints"],
    }


def run_self_test() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="init-train-run-selftest-") as raw_tmp:
        tmp = Path(raw_tmp)
        cfg = {
            "paths": {
                "train_workspace_root": str(tmp / "runs"),
                "train_registry": str(tmp / "d_train" / "registry.json"),
                "train_runs": str(tmp / "d_train" / "runs"),
                "tensorboard_logdir": str(tmp / "tb-runs"),
            }
        }
        res = init_train_run(
            run_id="20261204-demo-sft",
            title="Demo Standardized SFT Run",
            base_model="/opt/models/base-27b",
            nodes=["gpu-node-01", "gpu-node-02"],
            gpu_count=16,
            register=True,
            link_tb=True,
            cfg_override=cfg,
        )
        rdir = Path(res["run_dir"])
        all_dirs = all((rdir / sub).is_dir() for sub in ("config", "logs", "tensorboard", "checkpoints", "selection"))
        manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
        checks.append({
            "name": "standard_layout_and_manifest",
            "passed": all_dirs and manifest["schema"] == SCHEMA_VERSION and manifest["selection_policy"]["trigger"] == "on_run_terminal",
        })
        reg = json.loads(Path(cfg["paths"]["train_registry"]).read_text(encoding="utf-8"))
        checks.append({
            "name": "registry_and_tb_link",
            "passed": reg["runs"][0]["id"] == "20261204-demo-sft" and Path(res["tb_link_path"]).is_symlink(),
        })
    return {"v": 1, "status": "pass" if all(c["passed"] for c in checks) else "fail", "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--title", default="")
    ap.add_argument("--base-model", default=os.environ.get("POSTTRAIN_BASE_MODEL", "./models/base-model"))
    ap.add_argument("--public-alias", default="")
    ap.add_argument("--warm-start-from", default="")
    ap.add_argument("--model-type", default="qwen3_5")
    ap.add_argument("--template", default="qwen3_thinking")
    ap.add_argument("--chat-template-path", default="")
    ap.add_argument("--train-jsonl", default="")
    ap.add_argument("--train-sha256", default="")
    ap.add_argument("--val-jsonl", default="")
    ap.add_argument("--val-sha256", default="")
    ap.add_argument("--data-qa-receipt", default="")
    ap.add_argument("--leak-receipt", default="")
    ap.add_argument("--audit-receipt", default="")
    ap.add_argument("--nodes", default="", help="Comma-separated node names, e.g. gpu-node-01,gpu-node-02")
    ap.add_argument("--gpu-count", type=int, default=None)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--max-eval-candidates", type=int, default=2)
    ap.add_argument("--min-progress-frac", type=float, default=0.25)
    ap.add_argument("--register", action="store_true", help="Register into D/train/registry.json & mirror run_manifest.json.")
    ap.add_argument("--link-tb", action="store_true", help="Create symlink inside tensorboard_logdir/<run_id>.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            out = run_self_test()
            print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
            return 0 if out["status"] == "pass" else 1
        if not args.run_id:
            raise ValueError("--run-id is required")
        node_list = [n.strip() for n in args.nodes.split(",") if n.strip()]
        out = init_train_run(
            run_id=args.run_id,
            title=args.title or args.run_id,
            base_model=args.base_model,
            runs_root=args.runs_root,
            public_alias=args.public_alias or None,
            warm_start_from=args.warm_start_from or None,
            model_type=args.model_type,
            template=args.template,
            chat_template_path=args.chat_template_path or None,
            train_jsonl=args.train_jsonl or None,
            train_sha256=args.train_sha256 or None,
            val_jsonl=args.val_jsonl or None,
            val_sha256=args.val_sha256 or None,
            data_qa_receipt=args.data_qa_receipt or None,
            leak_receipt=args.leak_receipt or None,
            audit_receipt=args.audit_receipt or None,
            nodes=node_list,
            gpu_count=args.gpu_count,
            max_eval_candidates=args.max_eval_candidates,
            min_progress_frac=args.min_progress_frac,
            register=args.register,
            link_tb=args.link_tb,
        )
        print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "TRAIN_RUN_INIT_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
