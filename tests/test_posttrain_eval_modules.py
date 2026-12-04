"""Offline regression tests for rsi/eval_runner.py and rsi/eval_compare.py (RSI v1.1)."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "rsi"))

import eval_compare as ec  # noqa: E402
import eval_runner as er  # noqa: E402

_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_eval_runner_redlines_gpu_selection_and_symlink_guard(tmp_path: Path) -> None:
    cfg = er._load_rsi_config()
    er._check_host_allowed("gpu-node-01", cfg)
    er._check_host_allowed("gpu-node-02", cfg)
    with pytest.raises(ValueError, match="forbidden"):
        er._check_host_allowed("gpu-node-forbidden", {"redlines": {"forbidden_hosts": ["gpu-node-forbidden"]}})

    gpus = [
        {"index": 0, "name": "H100", "memory_used_mib": 12000, "memory_total_mib": 81559},
        {"index": 1, "name": "H100", "memory_used_mib": 0, "memory_total_mib": 81559},
        {"index": 2, "name": "H100", "memory_used_mib": 0, "memory_total_mib": 81559},
        {"index": 3, "name": "H100", "memory_used_mib": 0, "memory_total_mib": 81559},
    ]
    chosen, gname = er.select_idle_gpus(gpus=gpus, reserved={1}, requested_cards=None, needed=2)
    assert chosen == [2, 3]
    assert gname == "H100"

    none_c, reason = er.select_idle_gpus(gpus=gpus, reserved={1, 2}, requested_cards=None, needed=2)
    assert none_c == []
    assert "idle unreserved" in reason

    # Symlink output must be refused
    real_d = tmp_path / "real"
    real_d.mkdir()
    link_d = tmp_path / "link"
    link_d.symlink_to(real_d, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        er.run_eval_orchestrator(
            arms=[("base", "/tmp/base")],
            out_dir=link_d / "out",
            dry_run=True,
            skip_model_dir_check=True,
        )


def test_eval_runner_request_cli_dry_run_and_self_test(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rsi" / "eval_runner.py"), "--self-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["status"] == "pass"

    req = tmp_path / "eval_req.json"
    out_rcpt = tmp_path / "eval_run_receipt.json"
    req.write_text(
        json.dumps({
            "arms": {"base": "/tmp/base", "cand": "/tmp/cand"},
            "out_dir": str(tmp_path / "eval_out"),
            "host": "gpu-node-01",
            "tp": 2,
            "chat_template": "",
            "dry_run": True,
            "skip_model_dir_check": True,
        }),
        encoding="utf-8",
    )
    res2 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rsi" / "eval_runner.py"), "--request", str(req), "--output", str(out_rcpt)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res2.returncode == 0, res2.stderr
    doc = json.loads(res2.stdout)
    assert doc["status"] == "dry_run_ok"
    assert out_rcpt.is_file()


def test_eval_compare_dual_baseline_flip_judge_and_guardrails(tmp_path: Path) -> None:
    assert ec.exact_sign_test_one_sided_p(4, 1) == 0.1875
    assert ec.exact_sign_test_one_sided_p(0, 0) is None

    b_png = tmp_path / "base.png"
    c_png = tmp_path / "cand.png"
    b_png.write_bytes(_TINY_PNG)
    c_png.write_bytes(_TINY_PNG)

    mf_base = tmp_path / "mf_base.json"
    mf_cand = tmp_path / "mf_cand.json"
    mf_base.write_text(
        json.dumps({"items": [{"id": "m1", "ok": True, "finish_reason": "stop", "reasoning_chars": 500, "content_chars": 80, "content": "ok", "tool_calls_count": 1, "tool_call_names": ["Read"], "tool_calls": [{"name": "Read"}], "has_no_content_leak": False}]}),
        encoding="utf-8",
    )
    mf_cand.write_text(
        json.dumps({"items": [{"id": "m1", "ok": True, "finish_reason": "stop", "reasoning_chars": 480, "content_chars": 90, "content": "done", "tool_calls_count": 1, "tool_call_names": ["Read"], "tool_calls": [{"name": "Read"}], "has_no_content_leak": False}]}),
        encoding="utf-8",
    )

    same_cfg = {
        "gpu_model": "H100",
        "vllm_image": "vllm:0.25.1",
        "tp_size": 2,
        "chat_template_sha256": "a" * 64,
        "seed": 42,
        "reasoning_parser": "qwen3",
        "tool_call_parser": "qwen3_coder",
        "serving_contract_sha256": "b" * 64,
    }
    report = {
        "arms": {
            "base": {
                "arm": "base",
                "effective_serving_config": same_cfg,
                "suite_a_protocol": [{"id": "p1", "ok": True}],
                "suite_b_vl": [{"id": "v1", "ok": True}],
                "suite_c_threejs": [{"id": "t1", "ok": False, "hero_png": str(b_png), "non_blank": False}],
                "suite_d_blender": [{"id": "b1", "ok": False, "render_png": str(b_png), "non_blank": False}],
                "suite_e_mf20": {"out_json": str(mf_base)},
            },
            "champ": {
                "arm": "champ",
                "effective_serving_config": same_cfg,
                "suite_a_protocol": [{"id": "p1", "ok": True}],
                "suite_b_vl": [{"id": "v1", "ok": True}],
                "suite_c_threejs": [{"id": "t1", "ok": True, "hero_png": str(c_png), "non_blank": True}],
                "suite_d_blender": [{"id": "b1", "ok": False, "render_png": str(b_png), "non_blank": False}],
                "suite_e_mf20": {"out_json": str(mf_base)},
            },
            "cand": {
                "arm": "cand",
                "effective_serving_config": same_cfg,
                "suite_a_protocol": [{"id": "p1", "ok": True}],
                "suite_b_vl": [{"id": "v1", "ok": True}],
                "suite_c_threejs": [{"id": "t1", "ok": True, "hero_png": str(c_png), "non_blank": True}],
                "suite_d_blender": [{"id": "b1", "ok": True, "render_png": str(c_png), "non_blank": True}],
                "suite_e_mf20": {"out_json": str(mf_cand)},
            },
        }
    }
    er_path = tmp_path / "eval_report.json"
    er_path.write_text(json.dumps(report), encoding="utf-8")

    def fake_judge(_url, _key, _model, messages, **_kw):
        txt = messages[1]["content"][0]["text"]
        a_nb = '"non_blank": true' in txt.split("Arm B 运行态事实:")[0]
        b_nb = '"non_blank": true' in txt.split("Arm B 运行态事实:")[1]
        winner = "A" if (a_nb and not b_nb) else ("B" if (b_nb and not a_nb) else "tie")
        return (
            {
                "winner": winner,
                "quality_gap": "decisive" if winner != "tie" else "none",
                "is_real_defect": False,
                "defect_target": "none",
                "repair_owner": "none",
                "cause_tag": "none",
                "visual_a_zh": "ok" if a_nb else "blank",
                "visual_b_zh": "ok" if b_nb else "blank",
                "reason_zh": "non-blank beats blank",
            },
            {"response_model": "kimi-k3.1-pro", "usage": {"prompt_tokens": 150, "cached_tokens": 80, "image_tokens": 100, "completion_tokens": 50, "total_tokens": 200}},
            None,
        )

    out_dir = tmp_path / "cmp_dual"
    rcpt_p = tmp_path / "eval_compare_receipt.json"
    rcpt, rc = ec.run_eval_compare(
        eval_report=er_path,
        base_arm="base",
        champion_arm="champ",
        candidate_arm="cand",
        out_dir=out_dir,
        receipt_output=rcpt_p,
        provider="kimi",
        dispute_votes=3,
        judge_fn_override=fake_judge,
    )
    assert rc == 0
    assert rcpt["overall_verdict"] == "promote_ready"
    assert rcpt["vs_base_verdict"] == "pass"
    assert rcpt["vs_champion_verdict"] == "pass"
    assert rcpt["judge_model"] == "kimi-k3.1-pro"
    assert (out_dir / "COMPARISON.md").is_file()
    assert (out_dir / "paired_metrics.json").is_file()
    assert (out_dir / "showcase" / "index.html").is_file()

    # Refuses overwriting differing receipt
    with pytest.raises(RuntimeError, match="overwrite"):
        ec._write_immutable_receipt(rcpt_p, {**rcpt, "overall_verdict": "reject"})

    # Rejects silent provider/model mismatch
    with pytest.raises(ValueError, match="mismatch"):
        ec.run_eval_compare(
            eval_report=er_path,
            base_arm="base",
            candidate_arm="cand",
            out_dir=tmp_path / "cmp_bad_pool",
            provider="kimi",
            model="deepseek-v4.1-flash-1017",
            judge_fn_override=fake_judge,
        )

    # CLI --self-test
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rsi" / "eval_compare.py"), "--self-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["status"] == "pass"


def test_eval_compare_multiview_collection_and_contact_sheet(tmp_path: Path) -> None:
    from PIL import Image

    tjs_dir = tmp_path / "tjs_case"
    tjs_dir.mkdir()
    for name, color in (
        ("hero.png", (30, 80, 140)),
        ("orbit_left.png", (40, 110, 120)),
        ("orbit_right.png", (90, 80, 150)),
        ("orbit_top.png", (60, 130, 90)),
        ("interact_0.png", (140, 90, 50)),
    ):
        Image.new("RGB", (320, 240), color).save(tjs_dir / name)

    imgs = ec._collect_3d_case_images({"hero_png": str(tjs_dir / "hero.png")}, "threejs")
    labels = [lbl for lbl, _ in imgs]
    assert labels[:5] == ["hero", "orbit_left", "orbit_right", "orbit_top", "interact_0"]

    packet, views = ec._build_arm_visual_packet(imgs)
    assert len(packet) == 2
    assert packet[0][0].startswith("hero")
    assert "multi-angle" in packet[1][0]
    assert packet[1][1].startswith("data:image/jpeg;base64,")
    assert "orbit_top" in views

    # Blender single hero + extra multi-view angles
    bld_dir = tmp_path / "bld_case"
    bld_dir.mkdir()
    for name, color in (
        ("render.png", (80, 40, 40)),
        ("view_side.png", (90, 60, 40)),
        ("view_back.png", (70, 50, 80)),
        ("view_top.png", (50, 90, 70)),
    ):
        Image.new("RGB", (320, 240), color).save(bld_dir / name)
    b_imgs = ec._collect_3d_case_images({"render_png": str(bld_dir / "render.png")}, "blender")
    assert [lbl for lbl, _ in b_imgs] == ["render_hero", "view_side", "view_back", "view_top"]
    b_sheet = ec._build_multiview_sheet_bytes(b_imgs)
    assert b_sheet is not None and len(b_sheet) > 5000
