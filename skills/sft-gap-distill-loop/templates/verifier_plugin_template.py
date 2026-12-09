"""
Template Domain Plugin (~60 lines) for sft-gap-distill-loop.

Copy this file for any new domain and implement:
  - create_seeder(cfg) -> SeedAdapter
  - create_verifier(cfg) -> VerifierAdapter
"""
from __future__ import annotations

import random
import re
from typing import Any

from plugin_base import SeedAdapter, SeedTask, VerifierAdapter, VerifyResult


class CustomDomainSeeder(SeedAdapter):
    """Generate brand-new carrier tasks from external clean corpora or programmatic engines
    matching the diagnosed B01 failure skeletons in `recipe`."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def generate_seeds(self, recipe: dict[str, Any], *, seed: int = 20261207) -> list[SeedTask]:
        rng = random.Random(seed)
        tasks: list[SeedTask] = []
        for alloc in recipe.get("allocations", []):
            stratum = str(alloc["stratum"])
            n = int(alloc.get("recommended_samples", 10))
            for i in range(n):
                a, b = rng.randint(11, 99), rng.randint(11, 99)
                tasks.append(
                    SeedTask(
                        task_id=f"{stratum}_{i:05d}",
                        track=str(self.cfg.get("domain_name", "custom")),
                        stratum=stratum,
                        prompt=f"[{stratum}] Compute {a} * {b} without external tools.",
                        ground_truth=str(a * b),
                        question_type="short_answer",
                        meta={"failure_skeleton": alloc.get("failure_skeleton", "")},
                    )
                )
        return tasks


class CustomDomainVerifier(VerifierAdapter):
    """Deterministic ground-truth-first verifier for the domain."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def precheck_seed(self, task: SeedTask) -> tuple[bool, str]:
        if not task.prompt.strip():
            return False, "empty_prompt"
        return True, "ok"

    def verify(self, task: SeedTask, content: str, reasoning: str) -> VerifyResult:
        m = re.findall(r"\\boxed\{([^}]*)\}", content)
        pred = m[-1].strip() if m else content.strip().splitlines()[-1].strip() if content.strip() else ""
        passed = pred == str(task.ground_truth).strip()
        return VerifyResult(passed=passed, extracted_answer=pred, method="exact_match", details={"gt": task.ground_truth})


def create_seeder(cfg: dict[str, Any]) -> SeedAdapter:
    return CustomDomainSeeder(cfg)


def create_verifier(cfg: dict[str, Any]) -> VerifierAdapter:
    return CustomDomainVerifier(cfg)
