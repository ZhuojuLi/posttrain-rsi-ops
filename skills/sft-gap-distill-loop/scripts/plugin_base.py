"""
Minimal domain-agnostic plugin contracts for sft-gap-distill-loop.

To migrate the 6-stage closed loop to ANY new domain (finance, medical, legal, GUI,
tool-use, robotics, CAD, scientific code, etc.), implement ONLY:
  1. SeedAdapter.generate_seeds(recipe, seed) -> list[SeedTask]
  2. VerifierAdapter.verify(task, content, reasoning) -> VerifyResult
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
from typing import Any


@dataclass
class SeedTask:
    task_id: str
    track: str
    stratum: str  # subject / discipline / failure-skeleton tag
    prompt: str
    ground_truth: Any
    question_type: str = "short_answer"  # mcq | short_answer | code | custom
    options: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    vision_only: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifyResult:
    passed: bool
    extracted_answer: str = ""
    method: str = "plugin"
    details: dict[str, Any] = field(default_factory=dict)


class SeedAdapter:
    """Produces brand-new, non-leaking carrier tasks aligned to B01 failure skeletons."""

    def generate_seeds(self, recipe: dict[str, Any], *, seed: int = 20261207) -> list[SeedTask]:
        raise NotImplementedError


class VerifierAdapter:
    """Ground-truth-first verifier for a domain (symbolic, unit-test, visual gate, or rubric)."""

    def precheck_seed(self, task: SeedTask) -> tuple[bool, str]:
        """Optional pre-synthesis seed gate (e.g., visual blind-guess guard, mutation audit)."""
        return True, "ok"

    def verify(self, task: SeedTask, content: str, reasoning: str) -> VerifyResult:
        raise NotImplementedError


def load_plugin_module(plugin_path: str | Path):
    p = Path(plugin_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Plugin file not found: {p}")
    spec = importlib.util.spec_from_file_location(f"gap_loop_plugin_{p.stem}", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load plugin module from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
