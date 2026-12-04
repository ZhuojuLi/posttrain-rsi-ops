import json
import os
import subprocess
import pytest

from agentfork.core.config import DEFAULT_CONFIG
from agentfork.core.orchestrator import resolve_stage_route, run_goal, run_workflow
from agentfork.core.schema import WorkerStage


def test_role_routing_and_1x_agy_command(tmp_path):
    stages = [
        WorkerStage(name="scout", role="scout", prompt="Find entrypoints"),
        WorkerStage(name="code", role="coder", prompt="Edit file", depends_on=["scout"]),
        WorkerStage(name="qa", role="verifier", cli="pi", model="google/gemini-2.5-flash", prompt="Test", depends_on=["code"]),
    ]
    results = run_workflow(stages, cfg=DEFAULT_CONFIG, work_dir=str(tmp_path), dry_run=True)
    by_name = {r.stage: r for r in results}

    # Scout uses agy flash WITHOUT --agent (1x quota!)
    assert by_name["scout"].cli == "agy"
    assert by_name["scout"].model == "flash"
    assert "--agent" not in by_name["scout"].command
    assert "/.agentfork/runs/" in by_name["scout"].handoff_path

    # Coder uses codex exec
    assert by_name["code"].cli == "codex"
    assert by_name["code"].command[:2] == ["codex", "exec"]

    # Verifier uses overridden pi
    assert by_name["qa"].cli == "pi"
    assert by_name["qa"].command[:4] == ["pi", "-p", "--model", "google/gemini-2.5-flash"]


def test_per_run_isolation_prevents_stale_handoffs(tmp_path):
    calls = []

    def fake_runner(cmd, cwd, timeout):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"run-{len(calls)} ok", stderr="")

    st = [WorkerStage(name="scout", role="scout", prompt="Scan")]
    r1 = run_workflow(st, cfg=DEFAULT_CONFIG, work_dir=str(tmp_path), run_id="run-a", runner=fake_runner)
    r2 = run_workflow(st, cfg=DEFAULT_CONFIG, work_dir=str(tmp_path), run_id="run-b", runner=fake_runner)

    assert r1[0].handoff_path != r2[0].handoff_path
    assert "run-a" in r1[0].handoff_path
    assert "run-b" in r2[0].handoff_path
    assert "run-1 ok" in open(r1[0].handoff_path).read()
    assert "run-2 ok" in open(r2[0].handoff_path).read()


def test_run_goal_brain_plan_and_auto_retry_loop(tmp_path):
    """Verify Brain JSON planning + auto fresh-worker fix -> re-verify on failure."""
    invocations = []

    def fake_runner(cmd, cwd, timeout):
        invocations.append(cmd)
        prompt = cmd[-1]
        # 1. Brain planner returns a 3-stage JSON plan inside a fenced code block
        if "AgentFork Brain planner" in prompt:
            plan = {
                "stages": [
                    {"name": "scout", "role": "scout", "prompt": "Locate bug", "depends_on": []},
                    {"name": "implement", "role": "coder", "prompt": "Patch bug", "depends_on": ["scout"]},
                    {"name": "verify", "role": "verifier", "prompt": "Run pytest", "depends_on": ["implement"]},
                ]
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=f"```json\n{json.dumps(plan)}\n```", stderr="")
        # 2. First verify fails (rc=1) -> triggers auto fix-retry-1 + verify-retry-1
        if "stage=verify |" in prompt:
            return subprocess.CompletedProcess(cmd, 1, stdout="FAILED test_foo.py::test_edge", stderr="AssertionError")
        # 3. Retry fix and re-verify succeed
        return subprocess.CompletedProcess(cmd, 0, stdout="All tests passed", stderr="")

    summary = run_goal(
        "Fix edge case in foo.py",
        cfg=DEFAULT_CONFIG,
        work_dir=str(tmp_path),
        verify_cmd="pytest -q",
        max_retries=2,
        use_brain_planner=True,
        runner=fake_runner,
    )

    assert summary["succeeded"] is True
    assert summary["retries_used"] == 1
    stage_names = [r["stage"] for r in summary["results"]]
    assert stage_names == ["scout", "implement", "verify", "fix-retry-1", "verify-retry-1"]
    assert os.path.isfile(os.path.join(summary["run_dir"], "plan.json"))
    assert os.path.isfile(os.path.join(summary["run_dir"], "summary.json"))


def test_cycle_detection(tmp_path):
    stages = [
        WorkerStage(name="a", role="scout", prompt="A", depends_on=["b"]),
        WorkerStage(name="b", role="coder", prompt="B", depends_on=["a"]),
    ]
    with pytest.raises(ValueError, match="Cycle"):
        run_workflow(stages, cfg=DEFAULT_CONFIG, work_dir=str(tmp_path), dry_run=True)


def test_invalid_cli_raises():
    with pytest.raises(ValueError, match="Unsupported CLI"):
        resolve_stage_route(WorkerStage(name="x", role="scout", cli="unknown", prompt="hi"), DEFAULT_CONFIG)
