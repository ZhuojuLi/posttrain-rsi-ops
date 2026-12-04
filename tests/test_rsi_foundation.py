from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "rsi"))

import blue  # noqa: E402
import red  # noqa: E402
import registry  # noqa: E402
from eval_sanity import run_checks  # noqa: E402
from sandbox import run_sandbox  # noqa: E402


def _config(tmp_path: Path) -> dict:
    runtime = tmp_path / "runtime"
    return {
        "paths": {
            "checkpoint_root": str(tmp_path / "weights"),
            "train_registry": str(runtime / "train" / "registry.json"),
            "train_runs": str(runtime / "train" / "runs"),
        },
        "cadence_seconds": {"train_ops_stale_after": 900},
        "redlines": {
            "forbidden_hosts": ["gpu-node-forbidden"],
            "vram_gib": 72.0,
            "step_time_s": 215.0,
            "grad_norm_p95": 5.0,
        },
    }


def _checkpoint(tmp_path: Path, *, tokenizer: bool = True) -> Path:
    ckpt = tmp_path / "weights" / "experiment" / "checkpoints" / "v1" / "checkpoint-640"
    ckpt.mkdir(parents=True)
    shard = ckpt / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"weights")
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({
            "metadata": {"total_size": 7},
            "weight_map": {"layer": shard.name},
        }),
        encoding="utf-8",
    )
    (ckpt / "config.json").write_text("{}", encoding="utf-8")
    (ckpt / "latest_checkpointed_iteration.txt").write_text("640\n", encoding="utf-8")
    (ckpt / "iter_0000640").mkdir()
    if tokenizer:
        (ckpt / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
        (ckpt / "chat_template.jinja").write_text("template", encoding="utf-8")
    return ckpt


def test_registry_cli_registers_without_copying_weights(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path)
    original_bytes = (ckpt / "model-00001-of-00001.safetensors").read_bytes()
    cfg = _config(tmp_path)
    config_path = tmp_path / "config.json"
    request_path = tmp_path / "request.json"
    output_path = tmp_path / "receipt.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    request_path.write_text(
        json.dumps({"run_id": "run-001", "checkpoint": str(ckpt), "public_alias": "test-run"}),
        encoding="utf-8",
    )

    command = [
        sys.executable,
        str(REPO_ROOT / "rsi" / "registry.py"),
        "--config",
        str(config_path),
        "register",
        "--request",
        str(request_path),
        "--output",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "REGISTRY_OK"
    assert receipt["weights_copied"] == 0
    assert receipt["checkpoint"]["ready"] is True
    assert receipt["checkpoint"]["step"] == 640

    status_path = Path(receipt["outputs"]["status"])
    ready_path = Path(receipt["outputs"]["ckpt_ready"])
    registry_path = Path(receipt["outputs"]["registry"])
    assert status_path.is_file() and ready_path.is_file() and registry_path.is_file()
    assert json.loads(status_path.read_text(encoding="utf-8"))["checkpoints"][0]["ready"] is True
    assert json.loads(registry_path.read_text(encoding="utf-8"))["runs"][0]["id"] == "run-001"
    assert not list((tmp_path / "runtime").rglob("*.safetensors"))
    assert (ckpt / "model-00001-of-00001.safetensors").read_bytes() == original_bytes


def test_registry_rejects_missing_tokenizer_and_paths_outside_root(tmp_path: Path) -> None:
    missing_tokenizer = _checkpoint(tmp_path, tokenizer=False)
    cfg = _config(tmp_path)
    with pytest.raises(ValueError, match="tokenizer_config"):
        registry.inspect_request({"run_id": "run-001", "checkpoint": str(missing_tokenizer)}, cfg)

    outside = _checkpoint(tmp_path / "outside")
    with pytest.raises(ValueError, match="checkpoint_root"):
        registry.inspect_request({"run_id": "run-001", "checkpoint": str(outside)}, cfg)


def test_runtime_symlink_cannot_be_used_for_rsi_writes(tmp_path: Path) -> None:
    real = tmp_path / "real-runtime"
    real.mkdir()
    link = tmp_path / "runtime"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        red._safe_write_json(link / "round.json", {"ok": True})
    with pytest.raises(ValueError, match="symlink"):
        blue._validate_canonical_round_dir(
            link / "rounds" / "round-001",
            allowed_roots_override={real / "rounds"},
        )


def test_sandbox_timeout_and_four_evaluator_sanity_checks() -> None:
    infinite = run_sandbox({
        "argv": [sys.executable, "-c", "while True: pass"],
        "timeout_s": 0.1,
        "memory_mib": 128,
    })
    assert infinite["status"] == "timeout"
    assert infinite["timed_out"] is True
    assert infinite["workspace_removed"] is True
    assert "text" not in infinite["stdout"] and "text" not in infinite["stderr"]

    receipt = run_checks(None, "benchmark-test")
    assert receipt["status"] == "pass"
    assert receipt["evidence_kind"] == "synthetic_sanity_not_model_baseline"
    assert receipt["model_service_called"] is False
    by_name = {check["name"]: check for check in receipt["checks"]}
    assert by_name["golden_good"]["passed"] is True
    assert by_name["empty_response"]["passed"] is True
    assert by_name["budget_truncation"]["observed"]["max_tokens_simulated"] == 16
    assert by_name["infinite_loop"]["passed"] is True


def test_visual_judge_receives_multiview_and_observed_runtime(tmp_path: Path) -> None:
    visual = tmp_path / "visual"
    case_id = "visual-case"
    evidence_names = ("hero", "orbit_left", "orbit_right", "orbit_top", "interact_0", "interact_1")
    rows = []
    for arm in ("base", "candidate"):
        arm_dir = visual / "runs" / case_id / arm
        (arm_dir / "workspace/task").mkdir(parents=True)
        (arm_dir / "verify").mkdir(parents=True)
        for name in evidence_names:
            (arm_dir / "verify" / f"{name}.png").write_bytes(f"{arm}-{name}".encode())
        (arm_dir / "verify/verify.json").write_text(
            json.dumps({
                "runtime": {
                    "load_error": None,
                    "console_errors": [],
                    "page_errors": [],
                    "failed_requests": [],
                    "hero_stats": {"nonBlank": False},
                },
                "orbit": {
                    "responds": True,
                    "views": {name: {"nonBlank": True} for name in ("orbit_left", "orbit_right", "orbit_top")},
                },
                "controls": {"any_visual_change": True, "probed": [{"label": "start", "visual_change": True}]},
            }),
            encoding="utf-8",
        )
        rows.append({"case_id": case_id, "arm": arm, "L2_offline_webgl_clean": False, "L3_interactive_3d": False})
    (visual / "runs" / case_id / "base/workspace/task/reference-0.png").write_bytes(b"reference")
    (visual / "summary.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")

    captured = {}

    def fake_call(_url, _key, _model, messages, **kwargs):
        captured["messages"] = messages
        captured["kwargs"] = kwargs
        return (
            {
                "winner": "tie",
                "is_real_defect": False,
                "defect_target": "none",
                "repair_owner": "none",
                "cause_tag": "none",
                "reason_zh": "ok",
            },
            {"response_model": "mock", "usage": {"total_tokens": 1}, "usage_known": True},
            None,
        )

    with patch("red._call_deepseek_json", side_effect=fake_call):
        result = red.run_deepseek_inspection(
            env_file=None,
            out_dir=tmp_path / "round/inspection",
            visual_dir=visual,
            workers=1,
            dispute_votes=1,
            skip_preflight=True,
            allowed_roots_override={tmp_path},
        )

    messages = captured["messages"]
    content = messages[1]["content"]
    urls = [part["image_url"]["url"] for part in content if part.get("type") == "image_url"]
    assert len(urls) == 13
    assert captured["kwargs"]["max_tokens"] == 8192
    assert "不得从 L2/L3=false" in messages[0]["content"]
    assert "不得编造未提供的百分比" in messages[0]["content"]
    prompt = content[0]["text"]
    assert '"console_errors": []' in prompt
    assert '"orbit_responds": true' in prompt
    assert '"ui_control_effect": true' in prompt
    images = result["items"][0]["images"]
    assert len(images["base_evidence"]) == 6
    assert len(images["candidate_evidence"]) == 6
    assert result["evidence_coverage"]["visual_3d"]["full_six_view_cases"] == 1
    assert result["evidence_coverage"]["visual_3d"]["raw_runtime_cases"] == 1
    assert result["evidence_coverage"]["visual_3d"]["arm_evidence_images"] == 12
    assert result["items"][0]["runtime_evidence"]["base"]["orbit_responds"] is True


def test_cause_tag_aliases_do_not_create_false_attribution_dispute() -> None:
    tags = ("first_frame_blank", "blank_initial_frame", "render_timing_overexposure")
    attempts = [
        {
            "vote": index,
            "flipped": index == 2,
            "ok": True,
            "winner": "base",
            "is_real_defect": True,
            "defect_target": "candidate",
            "repair_owner": "model_posttrain",
            "cause_tag": tag,
            "onset_phase": "finalization",
            "reason_zh": "same semantic defect",
        }
        for index, tag in enumerate(tags, 1)
    ]
    result = red._aggregate_judge_votes(
        idx=1,
        case_id="semantic-majority",
        modality="visual_3d",
        votes_requested=3,
        attempts=attempts,
    )
    assert result["winner"] == "base"
    assert result["defect_target"] == "candidate"
    assert result["repair_owner"] == "model_posttrain"
    assert result["attribution_disputed"] is False
    assert result["cause_tag"] in tags


def test_text_judge_receives_complete_tool_arguments_and_explicit_previews() -> None:
    arguments = json.dumps({"command": "python3 -c \"print('complete')\" # " + "x" * 520})
    item = {
        "ok": True,
        "finish_reason": "tool_calls",
        "content": "c" * 1300,
        "content_chars": 1300,
        "reasoning_head": "reasoning preview",
        "reasoning_chars": 5000,
        "tool_calls": [{"function": {"name": "exec", "arguments": arguments}}],
        "usage": {},
    }
    formatted = red._format_arm_output(item)
    assert arguments in formatted
    assert "explicit_preview_truncation: original_chars=1300" in formatted
    assert "preview_only=true" in formatted
    assert "full_reasoning_chars=5000" in formatted

    request_summary = red._summarize_req_for_judge({
        "messages": [{"role": "assistant", "content": "", "tool_calls": item["tool_calls"]}],
        "tools": [],
    })
    assert arguments in request_summary
