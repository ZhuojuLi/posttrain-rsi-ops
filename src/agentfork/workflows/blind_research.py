"""Generalized multi-model parallel blind-research workflow and offline verification gate.

Pattern distilled from joint-research & distill-review:
1. Initialize an isolated run directory with a shared neutral `research-brief.md`.
2. Wave 1 (blind parallel): dispatch 2+ independent heterogeneous researchers concurrently;
   each researcher has `blind=True` and `readonly=True` so no sibling report can leak in.
3. Wave 2 (synthesis): only after all independent reports exist, a synthesizer reads every
   independent report and produces `README.md` preserving consensus, disagreements, and tradeoffs.
4. Verification gate (`verify_research_run`): deterministic 0-token checks for missing/empty
   deliverables, placeholder leftovers, broken relative links, identical copy-paste reports,
   and leaked secrets.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from agentfork.core.config import load_config
from agentfork.core.orchestrator import CommandRunner, _default_runner, new_run_id, run_workflow
from agentfork.core.schema import WorkerStage
from agentfork.guards.secret_guard import scan_text_for_secrets

PLACEHOLDER_MARKERS = ("【待完成】", "TODO:", "[PLACEHOLDER]", "TBD:")
MD_LINK_RE = re.compile(r"(?<!!)\[[^]]*\]\(([^)]+)\)")


@dataclass
class ResearcherSpec:
    name: str
    role: str = ""
    cli: str = ""
    model: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (s[:48].strip("-") or "research")


def parse_researcher_spec(raw: str, index: int) -> ResearcherSpec:
    """Parse specs like `agy:pro`, `codex`, `claude:sonnet`, or `analyst=agy:pro`."""
    spec = raw.strip()
    if not spec:
        raise ValueError("Empty researcher specification.")
    name = f"researcher-{index}"
    route = spec
    if "=" in spec:
        left, right = spec.split("=", 1)
        if left.strip():
            name = re.sub(r"[^a-zA-Z0-9_-]+", "-", left.strip())
        route = right.strip()
    if ":" in route:
        cli, model = route.split(":", 1)
        return ResearcherSpec(name=name, role=f"researcher_{index}", cli=cli.strip().lower(), model=model.strip())
    return ResearcherSpec(name=name, role=f"researcher_{index}", cli=route.strip().lower(), model="")


def default_researchers(cfg: dict[str, Any]) -> list[ResearcherSpec]:
    roles = cfg.get("roles") or {}
    r1 = roles.get("researcher_a") or {"cli": "agy", "model": "pro"}
    r2 = roles.get("researcher_b") or {"cli": "codex", "model": ""}
    return [
        ResearcherSpec(name="researcher-1", role="researcher_a", cli=str(r1.get("cli", "agy")), model=str(r1.get("model", ""))),
        ResearcherSpec(name="researcher-2", role="researcher_b", cli=str(r2.get("cli", "codex")), model=str(r2.get("model", ""))),
    ]


def build_research_brief(topic: str, questions: list[str], date_str: str) -> str:
    q_lines = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    return (
        f"# {topic}\n\n"
        f"Date: {date_str}\n\n"
        f"## Research Questions\n\n{q_lines}\n\n"
        "## Evidence & Independence Rules\n\n"
        "- Prioritize primary sources (papers, official docs, code with exact file:line, raw data).\n"
        "- State exact units and denominators for all numbers.\n"
        "- Separate verified facts, extrapolations, project recommendations, and unknowns.\n"
        "- Work strictly independently: do NOT read sibling researcher reports or synthesis drafts.\n"
        "- Do NOT modify project source code or shared decision ledgers, and never print credentials.\n"
    )


def verify_research_run(
    run_dir: str,
    *,
    min_chars: int = 120,
    require_synthesis: bool = True,
) -> dict[str, Any]:
    """Deterministic 0-token gate checking completeness, links, independence, and secret hygiene."""
    root = os.path.abspath(run_dir)
    errors: list[str] = []
    warnings: list[str] = []
    checked_files: dict[str, dict[str, Any]] = {}

    if not os.path.isdir(root):
        return {"status": "failed", "run_dir": root, "errors": [f"Run directory not found: {root}"], "warnings": [], "files": {}}

    manifest_path = os.path.join(root, "manifest.json")
    expected_reports: list[str] = []
    synthesis_rel = "README.md"
    if os.path.isfile(manifest_path):
        try:
            manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
            expected_reports = list(manifest.get("report_files") or [])
            synthesis_rel = str(manifest.get("synthesis_file") or "README.md")
        except Exception as exc:
            errors.append(f"Invalid manifest.json: {exc}")
    else:
        expected_reports = sorted(
            f for f in os.listdir(root) if f.endswith("-report.md") and os.path.isfile(os.path.join(root, f))
        )

    targets = list(expected_reports)
    if require_synthesis and synthesis_rel not in targets:
        targets.append(synthesis_rel)

    report_bodies: dict[str, str] = {}
    for rel in targets:
        full = rel if os.path.isabs(rel) else os.path.join(root, rel)
        name = os.path.relpath(full, root)
        if not os.path.isfile(full):
            errors.append(f"Missing report: {name}")
            checked_files[name] = {"exists": False, "chars": 0}
            continue
        text = open(full, "r", encoding="utf-8", errors="ignore").read()
        stripped = text.strip()
        checked_files[name] = {"exists": True, "chars": len(stripped)}
        if len(stripped) < min_chars:
            errors.append(f"Report too short ({len(stripped)} < {min_chars} chars): {name}")
        for marker in PLACEHOLDER_MARKERS:
            if marker in text:
                errors.append(f"Unfinished placeholder `{marker}` found in: {name}")
        for raw_target in MD_LINK_RE.findall(text):
            tgt = raw_target.strip().split()[0].strip("<>")
            if not tgt or tgt.startswith(("http://", "https://", "mailto:", "#", "file://")):
                continue
            local = os.path.normpath(os.path.join(os.path.dirname(full), tgt.split("#", 1)[0]))
            if not os.path.exists(local):
                errors.append(f"Broken relative link in {name}: {tgt}")
        secret_hits = scan_text_for_secrets(text, block_personal_paths=False)
        if secret_hits:
            errors.append(f"Potential secret detected in {name}: {', '.join(secret_hits)}")
        if rel in expected_reports:
            report_bodies[name] = stripped

    # Independence check: independent reports must not be identical copies
    names = list(report_bodies.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if report_bodies[names[i]] and report_bodies[names[i]] == report_bodies[names[j]]:
                errors.append(f"Non-independent identical reports detected: {names[i]} == {names[j]}")

    if len(expected_reports) < 2:
        warnings.append(f"Only {len(expected_reports)} independent report(s) found; blind research works best with >=2.")

    return {
        "status": "ok" if not errors else "failed",
        "run_dir": root,
        "errors": errors,
        "warnings": warnings,
        "files": checked_files,
        "scope": "Checks deliverables, placeholders, relative links, independence, and secret hygiene; human verification of primary facts still applies.",
    }


def run_blind_research(
    topic: str,
    questions: list[str],
    *,
    cfg: dict[str, Any] | None = None,
    work_dir: str = ".",
    out_dir: str = "",
    researchers: list[ResearcherSpec] | None = None,
    synthesizer_cli: str = "",
    synthesizer_model: str = "",
    skills: list[str] | None = None,
    context_files: list[str] | None = None,
    project: str = "",
    max_workers: int = 4,
    dry_run: bool = False,
    runner: CommandRunner = _default_runner,
) -> dict[str, Any]:
    """Run parallel independent blind research followed by disagreement-preserving synthesis."""
    if not questions:
        raise ValueError("At least one research question is required.")
    cfg = cfg or load_config()
    work_dir = os.path.abspath(work_dir)
    rid = new_run_id()
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    slug = slugify(topic)
    run_dir = os.path.abspath(out_dir) if out_dir else os.path.join(work_dir, ".agentfork", "research", f"{slug}-{date_str}-{rid[-6:]}")

    specs = researchers if researchers else default_researchers(cfg)
    if len(specs) < 2:
        raise ValueError("Blind research requires at least 2 independent researchers.")

    brief_path = os.path.join(run_dir, "research-brief.md")
    synthesis_path = os.path.join(run_dir, "README.md")
    report_files = [f"{sp.name}-report.md" for sp in specs]

    if not dry_run:
        os.makedirs(run_dir, exist_ok=True)
        with open(brief_path, "w", encoding="utf-8") as f:
            f.write(build_research_brief(topic, questions, date_str))
        manifest = {
            "run_id": rid,
            "topic": topic,
            "date": date_str,
            "questions": questions,
            "researchers": [sp.to_dict() for sp in specs],
            "report_files": report_files,
            "synthesis_file": "README.md",
            "skills": list(skills or []),
            "project": project,
        }
        with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    q_block = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    s_list = list(skills or [])
    c_list = list(context_files or [])
    stages: list[WorkerStage] = []

    for sp, rel_report in zip(specs, report_files):
        report_path = os.path.join(run_dir, rel_report)
        sibling_names = [f for f in report_files if f != rel_report] + ["README.md"]
        stages.append(
            WorkerStage(
                name=sp.name,
                role=sp.role or "researcher_a",
                cli=sp.cli,
                model=sp.model,
                cwd=work_dir,
                handoff_out=report_path,
                depends_on=[],
                skills=list(s_list),
                context_files=list(c_list),
                project=project,
                blind=True,
                readonly=True,
                prompt=(
                    f"Independent Blind Research Topic: {topic}\n\n"
                    f"Questions to answer:\n{q_block}\n\n"
                    f"Strict Independence Rules:\n"
                    f"- Do NOT read {', '.join(sibling_names)} or any other researcher's notes.\n"
                    f"- Cite primary sources (URLs, papers, or exact file:line) with units/denominators.\n"
                    f"- Separate verified facts, extrapolations, recommendations, and unknowns.\n"
                    f"- Write the complete Markdown report directly to `{report_path}`.\n\n"
                    "Required Sections: 1) Executive Summary, 2) Primary Evidence, "
                    "3) Analysis & Tradeoffs, 4) Unknowns & Limitations, 5) Sources."
                ),
            )
        )

    stages.append(
        WorkerStage(
            name="synthesize",
            role="synthesizer",
            cli=synthesizer_cli,
            model=synthesizer_model,
            cwd=work_dir,
            handoff_out=synthesis_path,
            depends_on=[sp.name for sp in specs],
            skills=list(s_list),
            context_files=list(c_list),
            project=project,
            blind=False,
            readonly=True,
            prompt=(
                f"Synthesize Independent Research Reports for Topic: {topic}\n\n"
                f"Questions:\n{q_block}\n\n"
                f"Independent reports produced: {', '.join(report_files)}\n"
                f"Write the consolidated report to `{synthesis_path}` containing:\n"
                "1. Executive Summary & applicability boundaries.\n"
                "2. Primary Evidence Table (verifying units and sources).\n"
                "3. Consensus, Explicit Disagreements, Unique Evidence, and Final Tradeoffs "
                "(NEVER hide or average away disagreements; preserve links to each independent report).\n"
                "4. Actionable Next Steps / Falsifiable Verification Plan & Open Unknowns.\n"
                "Do NOT modify the independent reports or project source files."
            ),
        )
    )

    results = run_workflow(
        stages,
        cfg=cfg,
        work_dir=work_dir,
        max_workers=max_workers,
        dry_run=dry_run,
        run_id=rid,
        runner=runner,
        stop_on_error=True,
    )

    verification = (
        {"status": "dry-run", "errors": [], "warnings": []}
        if dry_run
        else verify_research_run(run_dir)
    )
    succeeded = dry_run or (
        all(r.returncode == 0 for r in results) and verification["status"] == "ok"
    )
    summary = {
        "run_id": rid,
        "run_dir": run_dir,
        "topic": topic,
        "questions": questions,
        "succeeded": succeeded,
        "results": [r.to_dict() for r in results],
        "verification": verification,
    }
    if not dry_run:
        with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
