"""Heterogeneous Brain / Worker headless orchestrator across agy, claude, codex, and pi.

Supports:
- Per-run isolated handoff directories (`.agentfork/runs/<run_id>/handoffs/`)
  so stale handoffs from previous runs can never leak into a new run.
- Stage-level Skill mounting (`skills`) and project decision/context injection
  (`project` / `context_files`), plus `blind` and `readonly` isolation flags.
- `run_workflow`: DAG execution of explicit stages with dependency waves.
- `plan_from_goal`: invokes the configured `brain` CLI/model to decompose a
  natural-language goal into a structured multi-stage JSON plan.
- `run_goal`: autonomous end-to-end loop (Brain Plan -> Scout -> Coder ->
  Verifier, with automatic fresh-worker retry on verification failure).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable

from agentfork.adapters import agy, claude, codex, pi
from agentfork.core.config import load_config
from agentfork.core.schema import WorkerResult, WorkerStage
from agentfork.core.skills import ContextAttachment, resolve_context_files, resolve_skills

CLI_DRIVERS: dict[str, Callable[..., list[str]]] = {
    "agy": agy.build_headless_command,
    "claude": claude.build_headless_command,
    "codex": codex.build_headless_command,
    "pi": pi.build_headless_command,
}

CommandRunner = Callable[[list[str], str, int], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str], cwd: str, timeout_sec: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout_sec)


def new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{ts}-{uuid.uuid4().hex[:6]}"


def resolve_stage_route(stage: WorkerStage, cfg: dict[str, Any]) -> tuple[str, str]:
    roles = cfg.get("roles") or {}
    role_cfg = roles.get(stage.role) or {}
    cli = (stage.cli or role_cfg.get("cli") or "agy").strip().lower()
    model = (stage.model if stage.model != "" else str(role_cfg.get("model") or "")).strip()
    if cli not in CLI_DRIVERS:
        raise ValueError(f"Unsupported CLI backend: {cli!r}. Supported: {sorted(CLI_DRIVERS)}")
    return cli, model


def _build_worker_prompt(
    stage: WorkerStage,
    dep_handoffs: dict[str, str],
    handoff_path: str,
    *,
    skill_attachments: list[ContextAttachment] | None = None,
    context_attachments: list[ContextAttachment] | None = None,
) -> str:
    parts = [
        f"[AgentFork Worker | stage={stage.name} | role={stage.role}]",
        "Operating Rules:",
        "- Focus strictly on this single milestone; keep context lean (<180k).",
        "- Use `rg -n` or concise scripts instead of repeated full-file reads.",
        f"- Write your structured handoff (files changed, exact line ranges, commands run, pass/fail result, remaining issues) to `{handoff_path}`.",
        "- Return a compact <=10-line final summary.",
    ]
    if stage.readonly:
        parts.append(
            f"- READ-ONLY SCOPE: Do NOT modify project source files or shared decision ledgers; "
            f"only write your own deliverable to `{handoff_path}`."
        )
    if stage.blind:
        parts.append(
            "- BLIND ISOLATION: Work completely independently. Do NOT read sibling researcher reports, "
            "synthesis drafts, or other agents' conclusions before completing your own report."
        )

    if skill_attachments:
        parts.append("\nMounted Skills (follow these procedures and constraints):")
        for att in skill_attachments:
            parts.append(f"--- skill:{att.label} ({att.path}) ---\n{att.content}")

    if context_attachments:
        parts.append("\nProject Decisions & Reference Context:")
        for att in context_attachments:
            parts.append(f"--- {att.label} ({att.path}) ---\n{att.content}")

    if dep_handoffs and not stage.blind:
        parts.append("\nUpstream Handoffs:")
        for dep_name, text in dep_handoffs.items():
            snippet = text.strip()[:4000]
            parts.append(f"--- {dep_name} ---\n{snippet}")

    parts.append(f"\nTask:\n{stage.prompt}")
    return "\n".join(parts)


def run_stage(
    stage: WorkerStage,
    *,
    cfg: dict[str, Any],
    work_dir: str,
    dep_handoffs: dict[str, str],
    run_dir: str | None = None,
    dry_run: bool = False,
    runner: CommandRunner = _default_runner,
) -> WorkerResult:
    cli, model = resolve_stage_route(stage, cfg)
    cwd = stage.cwd or work_dir
    handoff_dir = os.path.join(run_dir, "handoffs") if run_dir else os.path.join(work_dir, ".agentfork", "runs", new_run_id(), "handoffs")
    if stage.handoff_out:
        handoff_path = os.path.abspath(stage.handoff_out)
        if not dry_run:
            os.makedirs(os.path.dirname(handoff_path), exist_ok=True)
    else:
        if not dry_run:
            os.makedirs(handoff_dir, exist_ok=True)
        handoff_path = os.path.join(handoff_dir, f"{stage.name}.md")

    # Resolve mounted skills and project/reference context early (also validates in --dry-run)
    skill_attachments = resolve_skills(
        stage.skills,
        skills_dirs=cfg.get("skills_dirs") or [],
        work_dir=cwd,
        max_chars=int(cfg.get("max_skill_chars", 6000)),
    )
    context_attachments = resolve_context_files(
        stage.context_files,
        work_dir=cwd,
        shared_dir=str(cfg.get("shared_dir") or ""),
        project=stage.project,
        max_chars=int(cfg.get("max_context_chars", 6000)),
    )

    # Never allow a pre-existing stale file at auto-generated handoff_path to masquerade as this run's output
    if not dry_run and not stage.handoff_out and os.path.isfile(handoff_path):
        try:
            os.remove(handoff_path)
        except OSError:
            pass

    prompt = _build_worker_prompt(
        stage,
        dep_handoffs,
        handoff_path,
        skill_attachments=skill_attachments,
        context_attachments=context_attachments,
    )
    cmd = CLI_DRIVERS[cli](prompt, model=model)
    skill_labels = [a.label for a in skill_attachments]
    ctx_paths = [a.path for a in context_attachments]

    if dry_run:
        return WorkerResult(
            stage=stage.name,
            role=stage.role,
            cli=cli,
            model=model,
            returncode=0,
            duration_sec=0.0,
            stdout_tail=f"[dry-run] {' '.join(cmd[:4])} <prompt:{len(prompt)} chars>",
            stderr_tail="",
            handoff_path=handoff_path,
            command=cmd,
            skills=skill_labels,
            context_files=ctx_paths,
        )

    t0 = time.monotonic()
    res = runner(cmd, cwd, stage.timeout_sec)
    dur = round(time.monotonic() - t0, 2)

    # Validate handoff: if worker did not create a non-empty file, synthesize one from stdout/stderr
    has_valid_handoff = os.path.isfile(handoff_path) and os.path.getsize(handoff_path) > 0
    if not has_valid_handoff:
        fallback_body = (res.stdout or "").strip()[-8000:] or (res.stderr or "").strip()[-4000:]
        if fallback_body:
            with open(handoff_path, "w", encoding="utf-8") as f:
                f.write(f"<!-- synthesized from worker output (rc={res.returncode}) -->\n{fallback_body}\n")

    return WorkerResult(
        stage=stage.name,
        role=stage.role,
        cli=cli,
        model=model,
        returncode=res.returncode,
        duration_sec=dur,
        stdout_tail="\n".join((res.stdout or "").splitlines()[-25:]),
        stderr_tail="\n".join((res.stderr or "").splitlines()[-15:]),
        handoff_path=handoff_path,
        command=cmd,
        skills=skill_labels,
        context_files=ctx_paths,
    )


def load_workflow(path: str) -> list[WorkerStage]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return parse_stages_data(data)


def _merge_unique(base: list[str], extra: list[str]) -> list[str]:
    out: list[str] = []
    for item in [*base, *extra]:
        s = str(item).strip()
        if s and s not in out:
            out.append(s)
    return out


def parse_stages_data(data: Any) -> list[WorkerStage]:
    default_skills: list[str] = []
    default_context: list[str] = []
    default_project = ""
    if isinstance(data, dict):
        raw_stages = data.get("stages")
        default_skills = [str(x) for x in (data.get("skills") or [])]
        default_context = [str(x) for x in (data.get("context_files") or [])]
        default_project = str(data.get("project") or "")
    else:
        raw_stages = data

    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("Workflow must contain a non-empty 'stages' list.")

    stages: list[WorkerStage] = []
    for item in raw_stages:
        stage_skills = _merge_unique(default_skills, [str(x) for x in (item.get("skills") or [])])
        stage_context = _merge_unique(default_context, [str(x) for x in (item.get("context_files") or [])])
        stages.append(
            WorkerStage(
                name=str(item["name"]),
                role=str(item.get("role", "coder")),
                prompt=str(item["prompt"]),
                cli=str(item.get("cli", "")),
                model=str(item.get("model", "")),
                cwd=str(item.get("cwd", "")),
                timeout_sec=int(item.get("timeout_sec", 600)),
                handoff_out=str(item.get("handoff_out", "")),
                depends_on=list(item.get("depends_on") or []),
                skills=stage_skills,
                context_files=stage_context,
                project=str(item.get("project", default_project)),
                blind=bool(item.get("blind", False)),
                readonly=bool(item.get("readonly", False)),
            )
        )
    return stages


def run_workflow(
    stages: list[WorkerStage],
    *,
    cfg: dict[str, Any] | None = None,
    work_dir: str = ".",
    max_workers: int = 4,
    dry_run: bool = False,
    run_id: str | None = None,
    runner: CommandRunner = _default_runner,
    stop_on_error: bool = True,
) -> list[WorkerResult]:
    """Execute a DAG of heterogeneous worker stages inside an isolated run directory."""
    cfg = cfg or load_config()
    work_dir = os.path.abspath(work_dir)
    rid = run_id or new_run_id()
    run_dir = os.path.join(work_dir, ".agentfork", "runs", rid)
    if not dry_run:
        os.makedirs(os.path.join(run_dir, "handoffs"), exist_ok=True)

    pending = {s.name: s for s in stages}
    completed: dict[str, WorkerResult] = {}
    ordered_results: list[WorkerResult] = []

    while pending:
        ready = [s for s in pending.values() if all(dep in completed for dep in s.depends_on)]
        if not ready:
            missing = {s.name: [d for d in s.depends_on if d not in completed] for s in pending.values()}
            raise ValueError(f"Cycle or missing dependency in workflow stages: {missing}")

        with ThreadPoolExecutor(max_workers=min(max_workers, len(ready))) as pool:
            futs = {}
            for st in ready:
                dep_handoffs: dict[str, str] = {}
                if not st.blind:
                    for dep in st.depends_on:
                        hp = completed[dep].handoff_path
                        if hp and os.path.isfile(hp):
                            with open(hp, "r", encoding="utf-8", errors="ignore") as f:
                                dep_handoffs[dep] = f.read()
                futs[
                    pool.submit(
                        run_stage,
                        st,
                        cfg=cfg,
                        work_dir=work_dir,
                        dep_handoffs=dep_handoffs,
                        run_dir=run_dir,
                        dry_run=dry_run,
                        runner=runner,
                    )
                ] = st

            for fut in as_completed(futs):
                st = futs[fut]
                res = fut.result()
                completed[st.name] = res
                ordered_results.append(res)
                del pending[st.name]
                if res.returncode != 0 and not dry_run and stop_on_error:
                    raise RuntimeError(
                        f"Stage '{st.name}' ({res.cli}) failed with exit code {res.returncode}: {res.stderr_tail}"
                    )

    if not dry_run:
        with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in ordered_results], f, ensure_ascii=False, indent=2)

    return ordered_results


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extract a JSON object from raw model output (handles fenced ```json blocks)."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("No JSON object found in Brain planner output.")


def default_goal_stages(
    goal: str,
    verify_cmd: str = "",
    *,
    skills: list[str] | None = None,
    context_files: list[str] | None = None,
    project: str = "",
) -> list[WorkerStage]:
    """Deterministic fallback 3-stage plan (Scout -> Implement -> Verify)."""
    s_list = list(skills or [])
    c_list = list(context_files or [])
    verify_prompt = (
        f"Run `{verify_cmd}` and verify the goal is completely met: {goal}. "
        "Exit with non-zero status if any test/check fails, and summarize exact failures."
        if verify_cmd
        else f"Run the project's test suite and linters to verify: {goal}. "
        "Exit with non-zero status if any check fails, and summarize exact failures."
    )
    return [
        WorkerStage(
            name="scout",
            role="scout",
            prompt=(
                f"Goal: {goal}\n"
                "Use `rg -n` and targeted reads to locate relevant files, entrypoints, tests, and exact line ranges. "
                "Do NOT edit any files."
            ),
            skills=list(s_list),
            context_files=list(c_list),
            project=project,
            readonly=True,
        ),
        WorkerStage(
            name="implement",
            role="coder",
            depends_on=["scout"],
            prompt=(
                f"Goal: {goal}\n"
                "Using the scout handoff, implement the minimal, clean code changes needed to achieve the goal."
            ),
            skills=list(s_list),
            context_files=list(c_list),
            project=project,
        ),
        WorkerStage(
            name="verify",
            role="verifier",
            depends_on=["implement"],
            prompt=verify_prompt,
            skills=list(s_list),
            context_files=list(c_list),
            project=project,
        ),
    ]


def plan_from_goal(
    goal: str,
    *,
    cfg: dict[str, Any],
    work_dir: str,
    verify_cmd: str = "",
    skills: list[str] | None = None,
    context_files: list[str] | None = None,
    project: str = "",
    dry_run: bool = False,
    runner: CommandRunner = _default_runner,
) -> list[WorkerStage]:
    """Invoke the configured `brain` role to decompose a goal into a JSON stage DAG."""
    if dry_run:
        return default_goal_stages(
            goal,
            verify_cmd=verify_cmd,
            skills=skills,
            context_files=context_files,
            project=project,
        )

    brain_stage = WorkerStage(
        name="brain-plan",
        role="brain",
        prompt=(
            "You are the AgentFork Brain planner. Decompose the following goal into a lean 2–4 stage DAG "
            "using roles `scout`, `coder`, and `verifier`. Never put parallel `coder` stages on overlapping files.\n"
            "Output ONLY valid JSON matching:\n"
            '{"stages": [{"name": "scout", "role": "scout", "prompt": "...", "depends_on": []}, ...]}\n\n'
            f"Goal: {goal}\n"
            + (f"Required verification command: {verify_cmd}\n" if verify_cmd else "")
        ),
        timeout_sec=180,
    )
    cli, model = resolve_stage_route(brain_stage, cfg)
    cmd = CLI_DRIVERS[cli](brain_stage.prompt, model=model)
    try:
        res = runner(cmd, work_dir, brain_stage.timeout_sec)
        if res.returncode == 0 and res.stdout.strip():
            plan_obj = _extract_json_block(res.stdout)
            if isinstance(plan_obj, dict):
                if skills and not plan_obj.get("skills"):
                    plan_obj["skills"] = list(skills)
                if context_files and not plan_obj.get("context_files"):
                    plan_obj["context_files"] = list(context_files)
                if project and not plan_obj.get("project"):
                    plan_obj["project"] = project
            return parse_stages_data(plan_obj)
    except Exception:
        pass
    return default_goal_stages(
        goal,
        verify_cmd=verify_cmd,
        skills=skills,
        context_files=context_files,
        project=project,
    )


def run_goal(
    goal: str,
    *,
    cfg: dict[str, Any] | None = None,
    work_dir: str = ".",
    verify_cmd: str = "",
    max_retries: int = 2,
    use_brain_planner: bool = True,
    max_workers: int = 4,
    skills: list[str] | None = None,
    context_files: list[str] | None = None,
    project: str = "",
    dry_run: bool = False,
    runner: CommandRunner = _default_runner,
) -> dict[str, Any]:
    """Autonomous end-to-end Brain/Worker loop with automatic verify -> fix retries."""
    cfg = cfg or load_config()
    work_dir = os.path.abspath(work_dir)
    rid = new_run_id()
    run_dir = os.path.join(work_dir, ".agentfork", "runs", rid)
    if not dry_run:
        os.makedirs(os.path.join(run_dir, "handoffs"), exist_ok=True)
    s_list = list(skills or [])
    c_list = list(context_files or [])

    stages = (
        plan_from_goal(
            goal,
            cfg=cfg,
            work_dir=work_dir,
            verify_cmd=verify_cmd,
            skills=s_list,
            context_files=c_list,
            project=project,
            dry_run=dry_run,
            runner=runner,
        )
        if use_brain_planner
        else default_goal_stages(
            goal,
            verify_cmd=verify_cmd,
            skills=s_list,
            context_files=c_list,
            project=project,
        )
    )

    if not dry_run:
        with open(os.path.join(run_dir, "plan.json"), "w", encoding="utf-8") as f:
            json.dump({"goal": goal, "stages": [s.__dict__ for s in stages]}, f, ensure_ascii=False, indent=2)

    all_results = run_workflow(
        stages,
        cfg=cfg,
        work_dir=work_dir,
        max_workers=max_workers,
        dry_run=dry_run,
        run_id=rid,
        runner=runner,
        stop_on_error=False,
    )

    # Automatic fresh-worker fix -> verify retry loop if the final stage failed
    retries_used = 0
    while not dry_run and all_results and all_results[-1].returncode != 0 and retries_used < max_retries:
        retries_used += 1
        failed = all_results[-1]
        fail_context = ""
        if failed.handoff_path and os.path.isfile(failed.handoff_path):
            with open(failed.handoff_path, "r", encoding="utf-8", errors="ignore") as f:
                fail_context = f.read()
        if not fail_context:
            fail_context = f"stdout:\n{failed.stdout_tail}\nstderr:\n{failed.stderr_tail}"

        fix_stage = WorkerStage(
            name=f"fix-retry-{retries_used}",
            role="coder",
            prompt=(
                f"Goal: {goal}\n"
                f"Previous verification stage `{failed.stage}` failed (rc={failed.returncode}). "
                "Fix the root cause cleanly without breaking passing tests."
            ),
            skills=list(s_list),
            context_files=list(c_list),
            project=project,
        )
        fix_res = run_stage(
            fix_stage,
            cfg=cfg,
            work_dir=work_dir,
            dep_handoffs={failed.stage: fail_context},
            run_dir=run_dir,
            dry_run=dry_run,
            runner=runner,
        )
        all_results.append(fix_res)

        reverify_stage = WorkerStage(
            name=f"verify-retry-{retries_used}",
            role="verifier",
            prompt=(
                f"Re-verify goal after fix attempt #{retries_used}: {goal}\n"
                + (f"Run `{verify_cmd}` and report exact pass/fail results." if verify_cmd else "Run tests/linters and report exact pass/fail results.")
            ),
            skills=list(s_list),
            context_files=list(c_list),
            project=project,
        )
        fix_handoff = ""
        if fix_res.handoff_path and os.path.isfile(fix_res.handoff_path):
            with open(fix_res.handoff_path, "r", encoding="utf-8", errors="ignore") as f:
                fix_handoff = f.read()
        ver_res = run_stage(
            reverify_stage,
            cfg=cfg,
            work_dir=work_dir,
            dep_handoffs={fix_stage.name: fix_handoff},
            run_dir=run_dir,
            dry_run=dry_run,
            runner=runner,
        )
        all_results.append(ver_res)

    succeeded = dry_run or (bool(all_results) and all_results[-1].returncode == 0)
    summary = {
        "run_id": rid,
        "run_dir": run_dir,
        "goal": goal,
        "succeeded": succeeded,
        "retries_used": retries_used,
        "results": [r.to_dict() for r in all_results],
    }
    if not dry_run:
        with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
