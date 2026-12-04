import copy
import json
import subprocess
import pytest

from agentfork.cli import main
from agentfork.core.config import DEFAULT_CONFIG
from agentfork.core.orchestrator import parse_stages_data, run_goal, run_stage
from agentfork.core.schema import WorkerStage
from agentfork.core.skills import discover_skills, parse_skill_frontmatter


def test_parse_skill_frontmatter_handles_multiline_and_plain():
    raw = (
        "---\n"
        "name: demo-skill\n"
        "description: >-\n"
        "  First line of description\n"
        "  second line.\n"
        "---\n\n"
        "# Demo Skill\nBody text.\n"
    )
    meta, body = parse_skill_frontmatter(raw)
    assert meta["name"] == "demo-skill"
    assert meta["description"] == "First line of description second line."
    assert "# Demo Skill" in body


def test_discover_and_mount_skills_and_project_decisions(tmp_path):
    skills_dir = tmp_path / "skills"
    (skills_dir / "sft-ops").mkdir(parents=True)
    (skills_dir / "sft-ops" / "SKILL.md").write_text(
        "---\nname: sft-ops\ndescription: SFT preflight checklist.\n---\n# SFT Ops\nCheck GBS >= 4*(PP-1).\n",
        encoding="utf-8",
    )
    shared_dir = tmp_path / "shared" / "demo-proj"
    shared_dir.mkdir(parents=True)
    (shared_dir / "decisions.md").write_text("# Decisions\nUse Full SFT with CP=1.\n", encoding="utf-8")

    extra_ctx = tmp_path / "notes.md"
    extra_ctx.write_text("Extra architecture constraint.", encoding="utf-8")

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["skills_dirs"] = [str(skills_dir)]
    cfg["shared_dir"] = str(tmp_path / "shared")

    found = discover_skills(cfg["skills_dirs"], work_dir=str(tmp_path))
    assert [s.name for s in found] == ["sft-ops"]

    st = WorkerStage(
        name="audit-launch",
        role="scout",
        prompt="Verify cluster config",
        skills=["sft-ops"],
        context_files=[str(extra_ctx)],
        project="demo-proj",
        readonly=True,
    )
    res = run_stage(st, cfg=cfg, work_dir=str(tmp_path), dep_handoffs={}, dry_run=True)
    prompt = res.command[-1]

    assert res.skills == ["sft-ops"]
    assert len(res.context_files) == 2
    assert "skill:sft-ops" in prompt
    assert "Check GBS >= 4*(PP-1)." in prompt
    assert "Use Full SFT with CP=1." in prompt
    assert "Extra architecture constraint." in prompt
    assert "READ-ONLY SCOPE" in prompt


def test_missing_skill_fails_fast_even_in_dry_run(tmp_path):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["skills_dirs"] = [str(tmp_path / "empty-skills")]
    st = WorkerStage(name="s1", role="scout", prompt="Do work", skills=["nonexistent-skill"])
    with pytest.raises(FileNotFoundError, match="nonexistent-skill"):
        run_stage(st, cfg=cfg, work_dir=str(tmp_path), dep_handoffs={}, dry_run=True)


def test_workflow_defaults_merge_into_stages(tmp_path):
    data = {
        "project": "proj-x",
        "skills": ["base-skill"],
        "stages": [
            {"name": "s1", "role": "scout", "prompt": "p1"},
            {"name": "s2", "role": "coder", "prompt": "p2", "skills": ["extra-skill"], "depends_on": ["s1"]},
        ],
    }
    stages = parse_stages_data(data)
    assert stages[0].project == "proj-x"
    assert stages[0].skills == ["base-skill"]
    assert stages[1].skills == ["base-skill", "extra-skill"]


def test_run_goal_propagates_skills_and_project_to_all_stages(tmp_path):
    skills_dir = tmp_path / "skills"
    (skills_dir / "clean-data").mkdir(parents=True)
    (skills_dir / "clean-data" / "SKILL.md").write_text("# Clean Data\nStrip billing headers.\n", encoding="utf-8")

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["skills_dirs"] = [str(skills_dir)]
    cfg["shared_dir"] = str(tmp_path / "shared")

    prompts = []

    def fake_runner(cmd, cwd, timeout):
        prompts.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    summary = run_goal(
        "Build trace validator",
        cfg=cfg,
        work_dir=str(tmp_path),
        use_brain_planner=False,
        skills=["clean-data"],
        runner=fake_runner,
    )
    assert summary["succeeded"] is True
    assert len(prompts) == 3
    assert all("Strip billing headers." in p for p in prompts)


def test_cli_skills_and_fork_dry_run_json(tmp_path, capsys):
    skills_dir = tmp_path / "skills"
    (skills_dir / "alpha").mkdir(parents=True)
    (skills_dir / "alpha" / "SKILL.md").write_text("---\nname: alpha\ndescription: Alpha skill\n---\nBody\n")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"skills_dirs": [str(skills_dir)], "shared_dir": str(tmp_path / "shared")}))

    rc = main(["--config", str(cfg_path), "skills", "--json", "--cwd", str(tmp_path)])
    assert rc == 0
    items = json.loads(capsys.readouterr().out)
    assert any(i["name"] == "alpha" for i in items)

    rc2 = main([
        "--config", str(cfg_path),
        "fork", "Inspect module",
        "--role", "scout",
        "--skill", "alpha",
        "--cwd", str(tmp_path),
        "--dry-run", "--json",
    ])
    assert rc2 == 0
    out = json.loads(capsys.readouterr().out)
    assert out["skills"] == ["alpha"]
