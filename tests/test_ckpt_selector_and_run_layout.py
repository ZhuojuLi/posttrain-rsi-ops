"""Offline regression tests for standardized training run layout, TensorBoard ckpt_selector, and run-terminal watch_trigger."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "rsi"))
sys.path.insert(0, str(REPO_ROOT / "train-ops" / "scripts"))

import ckpt_selector as cs  # noqa: E402
import init_train_run as itr  # noqa: E402
import watch_trigger as wt  # noqa: E402


def _make_hf_ckpt(ckpt_dir: Path, size_bytes: int = 128) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard = ckpt_dir / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"x" * size_bytes)
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": size_bytes}, "weight_map": {"w": shard.name}}),
        encoding="utf-8",
    )
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")


def test_init_train_run_self_test_and_cli(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "train-ops" / "scripts" / "init_train_run.py"), "--self-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["status"] == "pass"

    cfg = {
        "paths": {
            "train_workspace_root": str(tmp_path / "runs"),
            "train_registry": str(tmp_path / "d_train" / "registry.json"),
            "train_runs": str(tmp_path / "d_train" / "runs"),
            "tensorboard_logdir": str(tmp_path / "tb-runs"),
        }
    }
    out = itr.init_train_run(
        run_id="20261204-qwen38-sft-r2",
        title="Qwen3.8-27B Standard Run",
        base_model="/opt/models/base-27b",
        nodes=["gpu-node-01", "gpu-node-02"],
        gpu_count=16,
        register=True,
        link_tb=True,
        cfg_override=cfg,
    )
    rdir = Path(out["run_dir"])
    for sub in ("config", "logs", "tensorboard", "checkpoints", "selection"):
        assert (rdir / sub).is_dir()
    assert (rdir / "run_manifest.json").is_file()
    assert (rdir / "README.md").is_file()
    assert Path(out["train_run_manifest_copy"]).is_file()
    assert Path(out["tb_link_path"]).is_symlink()


def test_ckpt_selector_filters_warmup_grad_spike_and_overfit_and_respects_budget(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rsi" / "ckpt_selector.py"), "--self-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["status"] == "pass"

    run_dir = tmp_path / "runs" / "20261204-test-select"
    ckpt_dir = run_dir / "checkpoints"
    sel_dir = run_dir / "selection"
    (run_dir / "tensorboard").mkdir(parents=True)
    ckpt_dir.mkdir(parents=True)

    # 64: early warmup; 128: grad spike; 192: 0.720; 256: 0.702 (BEST); 320: 0.750 (OVERFIT)
    eval_curve = {64: 0.680, 128: 0.701, 192: 0.720, 256: 0.702, 320: 0.750}
    for s in sorted(eval_curve):
        _make_hf_ckpt(ckpt_dir / f"checkpoint-{s}")

    log_lines = []
    for s in range(1, 321):
        gn = 6.5 if 118 <= s <= 128 else 0.42
        log_lines.append(json.dumps({
            "iteration": f"{s}/320",
            "loss": round(max(0.4, 0.85 - 0.0012 * s), 5),
            "grad_norm": gn,
            "learning_rate": 1e-5 if s <= 256 else 2e-6,
        }))
        if s in eval_curve:
            log_lines.append(json.dumps({"iteration": f"{s}/320", "eval_loss": eval_curve[s]}))
    (ckpt_dir / "logging.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    manifest = {
        "v": 1,
        "schema": "train-run-manifest-v1",
        "run_id": "20261204-test-select",
        "title": "Grad Spike + Overfit Test",
        "layout": "standard_v1",
        "phase": "finished",
        "steps_total": 320,
        "model": {"base_model": "/tmp/base"},
        "paths": {
            "run_dir": str(run_dir),
            "checkpoints_dir": str(ckpt_dir),
            "tensorboard_dir": str(run_dir / "tensorboard"),
            "selection_dir": str(sel_dir),
            "logging_jsonl": str(ckpt_dir / "logging.jsonl"),
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cfg = {"paths": {"train_runs": str(tmp_path / "d_train" / "runs"), "train_registry": str(tmp_path / "d_train" / "registry.json")}}

    rcpt, rc = cs.select_run_checkpoints(run_dir=run_dir, max_candidates=2, cfg_override=cfg)
    assert rc == 0
    # Overfit final @320 must NOT waste a second GPU eval slot -> only step 256 selected!
    assert [c["step"] for c in rcpt["selected_candidates"]] == [256]
    by_s = {c["step"]: c for c in rcpt["all_checkpoints"]}
    assert by_s[64]["decision"] == "skipped_early_warmup"
    assert by_s[128]["decision"] == "skipped_grad_spike"
    assert by_s[320]["decision"] == "skipped_post_overfit"
    assert Path(rcpt["artifacts"]["eval_request_json"]).is_file()
    assert Path(rcpt["artifacts"]["tb_plot_png"]).is_file()

    # Refuses overwriting differing immutable receipt
    rcpt_p = sel_dir / "ckpt_selection_receipt.json"
    with pytest.raises(RuntimeError, match="overwrite"):
        cs._write_immutable_receipt(rcpt_p, {**rcpt, "selected_count": 99})


def test_watch_trigger_groups_oom_ckpts_and_triggers_once_on_run_terminal(tmp_path: Path) -> None:
    d_train = tmp_path / "d_train" / "runs"
    d_rsi = tmp_path / "d_rsi"
    d_inbox = tmp_path / "d_inbox"
    d_inbox.mkdir(parents=True)

    # Run A: still running with 5 intermediate OOM checkpoints -> 0 actionable triggers!
    run_a = d_train / "20261204-running"
    (run_a / "ckpt_ready").mkdir(parents=True)
    ckpts_a = []
    for step in (64, 128, 192, 256, 320):
        ckpts_a.append({"step": step, "ready": True})
        (run_a / "ckpt_ready" / f"{step}.json").write_text(
            json.dumps({"event_id": f"run_a:step-{step}:abc", "run_id": "20261204-running", "step": step, "integrity": {"shards_ok": True}}),
            encoding="utf-8",
        )
    (run_a / "status.json").write_text(
        json.dumps({
            "run_id": "20261204-running",
            "public_alias": "running-demo",
            "title": "Running Demo",
            "phase": "running",
            "checkpoints": ckpts_a,
            "resources": {"reserved_gpus": [0, 1, 2, 3]},
            "metrics": {"best_eval_loss": {"step": 256, "value": 0.72}},
        }),
        encoding="utf-8",
    )

    # Run B: finished with 15 intermediate OOM checkpoints & 0 reserved GPUs -> EXACTLY 1 pending_run_selections!
    run_b = d_train / "20261204-finished"
    (run_b / "ckpt_ready").mkdir(parents=True)
    ckpts_b = []
    for i in range(1, 16):
        step = i * 64
        ckpts_b.append({"step": step, "ready": True})
        (run_b / "ckpt_ready" / f"{step}.json").write_text(
            json.dumps({"event_id": f"run_b:step-{step}:xyz", "run_id": "20261204-finished", "step": step, "integrity": {"shards_ok": True}}),
            encoding="utf-8",
        )
    (run_b / "status.json").write_text(
        json.dumps({
            "run_id": "20261204-finished",
            "public_alias": "finished-demo",
            "title": "Finished Demo",
            "phase": "finished",
            "checkpoints": ckpts_b,
            "resources": {"reserved_gpus": []},
            "metrics": {"best_eval_loss": {"step": 640, "value": 0.708}},
        }),
        encoding="utf-8",
    )

    cfg = {
        "paths": {
            "train_runs": str(d_train),
            "inbox_root": str(d_inbox),
            "rsi_state": str(d_rsi / "state.json"),
            "rsi_board_jsonl": str(d_rsi / "board.jsonl"),
        },
        "cadence_seconds": {"rsi_lead_poll": 1200},
    }
    st = wt.scan_triggers(cfg)
    assert st["actionable_count"] == 1
    assert [r["run_id"] for r in st["pending_run_selections"]] == ["20261204-finished"]
    assert st["pending_run_selections"][0]["complete_ckpts_count"] == 15
    assert st["running_oom_ckpts_by_run"] == {"20261204-running": 5}
    assert st["pending_ckpt_events"] == []

    # Binding the completed run marks all 15 OOM checkpoints handled in 1 shot
    st2 = wt.bind_run(cfg, "20261204-finished", "r02-demo")
    assert st2["actionable_count"] == 0
    assert st2["pending_run_selections"] == []
