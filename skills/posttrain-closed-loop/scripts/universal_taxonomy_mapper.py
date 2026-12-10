#!/usr/bin/env python3
"""2026 H2 3-Axis Multi-Label Cross-Benchmark Capability & Failure Coordinate Mapper.

Zero external dependencies (pure Python 3.10+ stdlib; zero secrets; zero hardcoded host paths).

Replaces flat single-label error waterfalls with a **3-Axis Multi-Label Capability Coordinate
System** designed to eliminate single-label order-sensitivity drift (~50pp swing in sequential
waterfalls, cf. arXiv:2611.13140):

  1. **Axis 1 — L1 Universal Atomic Capabilities (`C1..C6`, Independent Multi-Label)**:
     - `C1_perception_and_grounding`: Quantitative chart/diagram reading, multi-figure linking,
       long-prompt constraint extraction, anti-prior override, tool-output observation.
     - `C2_domain_knowledge`: PhD concepts, theorems, literature facts, domain conventions.
     - `C3_formalization_and_decomposition`: Problem -> mathematical model, governing equations,
       algorithmic skeleton, subproblem decomposition, fault localization.
     - `C4_reasoning_and_quantitative_precision`: Multi-hop symbolic/numeric derivation,
       dimensional/unit/sign conservation, global quantitative consistency.
     - `C5_executable_implementation`: Bug-free code translation, scientific library APIs/kwargs,
       numerical stability, array broadcasting/shape/edge handling.
     - `C6_compliance_and_calibration`: Strict output format / signature / `\\boxed{}` / tool-JSON
       schema compliance, budget calibration, abstention without wild extrapolation.
     *(Evaluated independently in parallel -> 0.00pp permutation/reversal drift!)*

  2. **Axis 2 — Static `Unified Subject × Modality Form` Metadata (Never mixed into Axis 1)**:
     - `unified_subject`: `Math` | `Physics_Materials` | `Chemistry_Biology` |
       `CS_Engineering` | `Humanities_Social_Business_Arts`
     - `modality_form`: `text_only` | `single_image` | `multi_image_chart_formula` | `code_execution`

  3. **Axis 3 — Orthogonal Failure Mechanism Tag (`M1..M4`, plus `M0_mastered_clean`)**:
     - `M1_single_axis_deficit`: Single L1 capability failed -> targeted single-skill SFT/RLVR.
     - `M2_multi_capability_coordination`: >=2 L1 capabilities co-failed -> composite chain synthesis.
     - `M3_reasoning_drift_overthinking`: Max-token rumination truncation (`finish_reason=="length"`),
       retry loop, or bloated `k/k` CoT (`>25K` rtok) -> shortest-clean SFT + `Stop-DPO`.
     - `M4_benchmark_defect`: Broken label/fixture, unverified/dirty Gold, over-tight tolerance, or
       student+teacher `both_fail` -> **physically isolate, NEVER feed into SFT/RLVR synthesis!**
     *(Orthogonal `competence_band`: `0_of_k` | `1_to_k_minus_1` | `k_of_k` drives SFT vs RLVR split.)*

  4. **Built-in 4 Cheap Reliability Audits & 3-View Executive Report**:
     - `6 × 6` Multi-Label Co-occurrence Matrix (`C_i × C_j`)
     - `--check-order-stability` (asserts `max_bucket_drift_pp <= 5.0` across `C1..C6` permutations)
     - `--check-kappa` (Cohen's kappa human-vs-model agreement gate `>= 0.65`)
     - `--extract-defect-queue` (auto-surfaces `M4_benchmark_defect` & `both_fail` items)
     - 3-View Checkpoint Output (`View 1` Profile & Co-occurrence, `View 2` `L1 × Subject` Heatmap,
       `View 3` `CRAFT`/`ImproveAnyTask` Top-ROI Focal Cells -> L2 Sub-Clusters & Synthesis Recipes)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Axis 1: L1 Universal Atomic Capabilities (`C1..C6`)
# ---------------------------------------------------------------------------
CAPABILITY_SPECS: tuple[tuple[str, int, str, str], ...] = (
    (
        "C1_perception_and_grounding",
        92,
        "strip_text_shortcut_and_enforce_visual_or_prompt_evidence_inventory_sft",
        "Quantitative chart/diagram reading, multi-figure linking, long-prompt constraint extraction, anti-prior override",
    ),
    (
        "C2_domain_knowledge",
        88,
        "grounded_domain_corpus_or_neutral_spec_coldstart_sft",
        "PhD concepts, theorems, literature facts, specialized symbols, domain conventions",
    ),
    (
        "C3_formalization_and_decomposition",
        90,
        "arm_a_v2_modeling_skeleton_sft_and_subproblem_decomposition",
        "Problem -> mathematical model, governing equations, algorithmic skeleton, subproblem decomposition",
    ),
    (
        "C4_reasoning_and_quantitative_precision",
        86,
        "multihop_derivation_sft_invariant_checklist_and_zpd_rlvr",
        "Multi-hop symbolic/numeric derivation, dimensional/unit/sign conservation, global quantitative consistency",
    ),
    (
        "C5_executable_implementation",
        89,
        "sandbox_verified_api_and_broadcast_robust_code_sft_rlvr",
        "Bug-free code translation, scientific library APIs/kwargs, numerical stability, broadcasting/edge handling",
    ),
    (
        "C6_compliance_and_calibration",
        82,
        "strict_schema_signature_contract_rlvr_and_stop_dpo_calibration",
        "Strict output format / signature / boxed schema compliance, token-budget calibration, principled abstention",
    ),
)

CAPABILITY_ORDER: list[str] = [c[0] for c in CAPABILITY_SPECS]
CAPABILITY_PRIORITY: dict[str, int] = {c[0]: c[1] for c in CAPABILITY_SPECS}
CAPABILITY_ACTION_MAP: dict[str, str] = {c[0]: c[2] for c in CAPABILITY_SPECS}
CAPABILITY_DESC_MAP: dict[str, str] = {c[0]: c[3] for c in CAPABILITY_SPECS}

# Axis 2: Canonical Static Subject & Modality Coordinates
UNIFIED_SUBJECT_ORDER: tuple[str, ...] = (
    "Math",
    "Physics_Materials",
    "Chemistry_Biology",
    "CS_Engineering",
    "Humanities_Social_Business_Arts",
)

MODALITY_FORM_ORDER: tuple[str, ...] = (
    "text_only",
    "single_image",
    "multi_image_chart_formula",
    "code_execution",
)

# Axis 3: Orthogonal Failure Mechanism Tags
MECHANISM_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "M1_single_axis_deficit",
        "targeted_single_capability_sft_or_zpd_rlvr",
        "Single L1 capability deficit without multi-axis cascade or benchmark defect",
    ),
    (
        "M2_multi_capability_coordination",
        "composite_multihop_arm_a_v2_synthesis_and_joint_rlvr",
        ">=2 L1 capabilities co-failed (e.g. C1+C4 chart derivation, C3+C5 algorithm+broadcast)",
    ),
    (
        "M3_reasoning_drift_overthinking",
        "shortest_clean_cot_compression_sft_and_zero_cost_stop_dpo",
        "Max-token rumination truncation (finish_reason=='length'), retry loop, or bloated k/k CoT (>25K rtok)",
    ),
    (
        "M4_benchmark_defect",
        "quarantine_isolate_never_feed_to_sft_or_rlvr",
        "Missing context, broken label/fixture, unverified Gold, over-tight tolerance, or student+teacher both_fail",
    ),
    (
        "M0_mastered_clean",
        "cap_at_10_to_16pct_d2_diversity_replay_anchor",
        "Fast, clean, non-truncated k/k mastered items retained strictly as anti-pendulum D2 anchors",
    ),
)

MECHANISM_ORDER: list[str] = [m[0] for m in MECHANISM_SPECS]
MECHANISM_ACTION_MAP: dict[str, str] = {m[0]: m[1] for m in MECHANISM_SPECS}
MECHANISM_DESC_MAP: dict[str, str] = {m[0]: m[2] for m in MECHANISM_SPECS}

# Backward-compatible legacy `B1..B7 + B0` constants for downstream scripts/tests
L1_TAXONOMY_SPECS: tuple[tuple[str, str, str], ...] = (
    ("B1_benchmark_and_gold_noise", "quarantine_or_fix_verifier", "Quarantined M4 benchmark/Gold defect"),
    ("B2_perception_and_grounding_deficit", CAPABILITY_ACTION_MAP["C1_perception_and_grounding"], CAPABILITY_DESC_MAP["C1_perception_and_grounding"]),
    ("B3_parametric_knowledge_and_api_gap", CAPABILITY_ACTION_MAP["C2_domain_knowledge"], CAPABILITY_DESC_MAP["C2_domain_knowledge"]),
    ("B4_multihop_reasoning_and_logic_break", CAPABILITY_ACTION_MAP["C3_formalization_and_decomposition"], CAPABILITY_DESC_MAP["C3_formalization_and_decomposition"]),
    ("B5_invariant_precision_and_contract_drift", CAPABILITY_ACTION_MAP["C6_compliance_and_calibration"], CAPABILITY_DESC_MAP["C6_compliance_and_calibration"]),
    ("B6_metacognitive_overthinking_and_loop", MECHANISM_ACTION_MAP["M3_reasoning_drift_overthinking"], MECHANISM_DESC_MAP["M3_reasoning_drift_overthinking"]),
    ("B7_stochastic_fragility_boundary_zpd", "zero_overlap_50_50_onpolicy_sft_and_rlvr", "Stochastic 1..(k-1)/k competence boundary"),
    ("B0_mastered_anchor", MECHANISM_ACTION_MAP["M0_mastered_clean"], MECHANISM_DESC_MAP["M0_mastered_clean"]),
)
L1_ORDER: list[str] = [b[0] for b in L1_TAXONOMY_SPECS]
L1_ACTION_MAP: dict[str, str] = {b[0]: b[1] for b in L1_TAXONOMY_SPECS}

# Clinical regex detectors
API_ERR_RE = re.compile(
    r"(?:unexpected keyword argument|has no attribute|cannot import name|No module named|"
    r"ModuleNotFoundError|ImportError|got an unexpected|takes \d+ positional arguments|"
    r"missing \d+ required (?:positional|keyword-only) argument)",
    re.I,
)
SHAPE_OR_RUNTIME_RE = re.compile(
    r"(?:operands could not be broadcast|shapes? .* not aligned|dimension mismatch|"
    r"IndexError|KeyError|ZeroDivisionError|ValueError|LinAlgError|singular matrix)",
    re.I,
)
NUMERIC_SCALE_HINT_RE = re.compile(
    r"(?:2\s*\*\s*pi|2π|factor of|sign error|off by one|1\s*/\s*n|normaliz|atol=|rtol=|allclose)",
    re.I,
)
SIMPLE_NUM_RE = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?\s*$", re.I)


# ---------------------------------------------------------------------------
# Record Field Normalization, Axis 2 Inference & Defect Guards
# ---------------------------------------------------------------------------
def _get_item(rec: dict[str, Any]) -> dict[str, Any]:
    return rec["item"] if isinstance(rec.get("item"), dict) else rec


def _get_item_id(rec: dict[str, Any]) -> str:
    for k in ("uuid", "id", "synth_id", "problem_id", "qid", "task_id"):
        if rec.get(k) is not None and str(rec[k]).strip():
            return str(rec[k]).strip()
    item = _get_item(rec)
    for k in ("uuid", "id", "source_id"):
        if item.get(k) is not None and str(item[k]).strip():
            return str(item[k]).strip()
    return "unknown_id"


def _find_prefixed_field(rec: dict[str, Any], suffixes: tuple[str, ...]) -> Any:
    excluded_prefixes = ("teacher_", "verifier_", "ref_", "reference_", "ds_", "gold_")
    for k, v in rec.items():
        kl = k.lower()
        if kl.startswith(excluded_prefixes):
            continue
        if any(kl.endswith(sfx) for sfx in suffixes) and v is not None:
            return v
    return None


def _get_rtok(rec: dict[str, Any]) -> float:
    for k in ("avg_rtok", "reasoning_tokens", "rtok", "median_rtok", "completion_tokens"):
        v = rec.get(k)
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v)
    pref_tok = _find_prefixed_field(rec, ("_reasoning_tokens", "_rtok", "_completion_tokens"))
    if isinstance(pref_tok, (int, float)) and math.isfinite(pref_tok):
        return float(pref_tok)
    rc = rec.get("reasoning_content") or rec.get("reasoning")
    if isinstance(rc, str) and rc:
        return len(rc) / 3.3
    return 0.0


def _get_pass_stats(rec: dict[str, Any]) -> tuple[int, int]:
    """Return `(k_trials, pass_count)`."""
    if isinstance(rec.get("k"), int) and isinstance(rec.get("pass_count"), int):
        return max(1, rec["k"]), max(0, rec["pass_count"])
    if isinstance(rec.get("n_trials"), int) and isinstance(rec.get("n_pass"), int):
        return max(1, rec["n_trials"]), max(0, rec["n_pass"])
    if isinstance(rec.get("n"), int) and isinstance(rec.get("c"), int):
        return max(1, rec["n"]), max(0, rec["c"])
    rollouts = rec.get("rollouts") or rec.get("samples") or rec.get("tries")
    if isinstance(rollouts, list) and rollouts:
        k = len(rollouts)
        c = sum(
            1
            for r in rollouts
            if isinstance(r, dict) and (r.get("ok") or r.get("passed") or (r.get("reward") or 0) > 0)
        )
        return k, c
    if "passed" in rec:
        return 1, (1 if rec["passed"] else 0)
    if "pass" in rec and isinstance(rec["pass"], bool):
        return 1, (1 if rec["pass"] else 0)
    pref_pass = _find_prefixed_field(rec, ("_pass", "_passed"))
    if isinstance(pref_pass, bool):
        return 1, (1 if pref_pass else 0)
    if "ok" in rec and "status" in rec:
        return 1, (1 if rec["ok"] else 0)
    if isinstance(rec.get("reward"), (int, float)):
        return 1, (1 if rec["reward"] > 0 else 0)
    return 1, 0


def _get_competence_band(k: int, c: int) -> str:
    if c <= 0:
        return "0_of_k"
    if c >= k:
        return "k_of_k"
    return "1_to_k_minus_1"


def _is_truncated(rec: dict[str, Any]) -> bool:
    if int(rec.get("truncation_count") or 0) > 0:
        return True
    if str(rec.get("finish_reason") or "").lower() == "length":
        return True
    pref_fin = _find_prefixed_field(rec, ("_finish_reason",))
    if str(pref_fin or "").lower() == "length":
        return True
    rollouts = rec.get("rollouts") or rec.get("samples") or rec.get("tries")
    if isinstance(rollouts, list):
        return any(
            isinstance(r, dict) and str(r.get("finish_reason") or r.get("fin") or "").lower() == "length"
            for r in rollouts
        )
    return False


def _get_images(rec: dict[str, Any]) -> list[str]:
    item = _get_item(rec)
    for src in (rec, item, item.get("metadata") if isinstance(item.get("metadata"), dict) else {}):
        for k in ("images", "image_paths"):
            v = src.get(k)
            if isinstance(v, list) and v:
                return [str(x) for x in v if x]
        if isinstance(src.get("image_path"), str) and src["image_path"].strip():
            return [src["image_path"].strip()]
    return []


def detect_domain(rec: dict[str, Any]) -> str:
    """Auto-detect `code | vision | agent | hle` from record schema."""
    if any(k in rec for k in ("tool_calls", "tool_retry_count", "identical_tool_retry_count", "agent_steps", "dangling_tool_call")) or (
        str(rec.get("scene") or "") == "agentic_tool_call"
    ):
        return "agent"
    if (
        any(k in rec for k in ("verify_mode", "assert_count", "candidate_code"))
        or str(rec.get("bucket") or "").startswith("track_b_")
        or str(rec.get("track") or "") in {"evol_scicode", "repo_grounded"}
    ):
        return "code"
    item = _get_item(rec)
    if (
        rec.get("is_multimodal") is True
        or str(item.get("modality") or "").lower() in {"multimodal", "vision", "image", "3d"}
        or bool(_get_images(rec))
        or rec.get("text_shortcut") is True
    ):
        if "slice" in rec and str(rec.get("slice", "")).startswith("slice_"):
            return "hle"
        return "vision"
    return "hle"


def infer_unified_subject(rec: dict[str, Any], eff_domain: str = "auto") -> str:
    """Map raw subject/domain/id cues deterministically onto the 5 canonical Axis-2 Unified Subjects."""
    if rec.get("unified_subject") in UNIFIED_SUBJECT_ORDER:
        return str(rec["unified_subject"])

    item = _get_item(rec)
    md = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    raw_tags = " ".join(
        str(x or "")
        for x in (
            rec.get("domain"),
            rec.get("subject"),
            item.get("subject"),
            item.get("domain"),
            md.get("subject"),
            md.get("category"),
            rec.get("pool"),
            rec.get("strategy"),
            _get_item_id(rec),
        )
    ).lower()

    if any(w in raw_tags for w in ("humanities", "social", "history", "law", "econom", "business", "finance", "philosoph", "art", "music", "linguist", "literature", "ethics", "politics")):
        return "Humanities_Social_Business_Arts"
    if any(w in raw_tags for w in ("chem", "bio", "med", "rdkit", "_bio", "pathvqa", "omnimed", "genet", "pharmac", "neuro", "ecolog", "clin")):
        return "Chemistry_Biology"
    if any(w in raw_tags for w in ("phys", "material", "astro", "quantum", "optic", "thermo", "mechan", "electromag", "relativ", " condense")):
        return "Physics_Materials"
    if any(w in raw_tags for w in ("math", "sympy", "algebra", "geometr", "calcul", "topolog", "combinator", "number_theory", "probabil")):
        return "Math"
    if any(w in raw_tags for w in ("cs", "ai", "comput", "engineer", "swe", "agent", "sklearn", "pandas", "networkx", "skimage", "software", "circuit", "control")):
        return "CS_Engineering"

    # Secondary cue inspection on code/prompt snippet for scientific coding items (e.g. `sevol_*_multi` / `srepo_*_scipy`)
    snippet = " ".join(
        str(x or "")[:1200]
        for x in (item.get("prompt"), rec.get("candidate_code"), rec.get("stderr"))
    ).lower()
    if any(w in snippet for w in ("hamiltonian", "schrodinger", "wavefunction", "photon", "lattice", "magnetic", "fluid", "reynolds", "plasma", "orbit")):
        return "Physics_Materials"
    if any(w in snippet for w in ("molecule", "protein", "dna", "rna", "enzyme", "stoichiom", "reaction_rate", "cell")):
        return "Chemistry_Biology"
    if any(w in snippet for w in ("eigenvalue", "polynomial", "galois", "hilbert", "banach", "riemann", "prime")):
        return "Math"
    return "CS_Engineering" if eff_domain in ("code", "agent") else "Physics_Materials"


def infer_modality_form(rec: dict[str, Any], eff_domain: str = "auto") -> str:
    """Map record deterministically onto the 4 canonical Axis-2 Modality Forms."""
    if rec.get("modality_form") in MODALITY_FORM_ORDER:
        return str(rec["modality_form"])
    dom = detect_domain(rec) if eff_domain == "auto" else eff_domain
    if dom == "code" or any(k in rec for k in ("verify_mode", "candidate_code", "assert_count")):
        return "code_execution"

    imgs = _get_images(rec)
    item = _get_item(rec)
    is_mm = bool(
        imgs
        or rec.get("is_multimodal") is True
        or str(item.get("modality") or "").lower() in {"multimodal", "vision", "image", "3d"}
        or rec.get("text_shortcut") is True
    )
    if not is_mm:
        return "text_only"

    vtype = str(item.get("vtype") or item.get("answer_type") or rec.get("track") or "").lower()
    src_tag = str(item.get("source") or item.get("pool") or rec.get("slice") or "").lower()
    if len(imgs) >= 2 or rec.get("multi_image") or ("cas" in vtype) or any(
        tag in src_tag for tag in ("charxiv", "scivqa", "chart")
    ):
        return "multi_image_chart_formula"
    return "single_image"


def detect_benchmark_defect_reasons(rec: dict[str, Any]) -> list[str]:
    """Identify `M4_benchmark_defect` & `both_fail` items that MUST be quarantined from SFT/RLVR."""
    reasons: list[str] = []
    if rec.get("dirty_gold") or rec.get("label_bug") or rec.get("broken_fixture"):
        reasons.append("broken_reference_label_or_fixture")
    if rec.get("judge_unparsed"):
        reasons.append("judge_unparsed_scorer_failure")
    if rec.get("tight_tolerance"):
        reasons.append("over_tight_numeric_tolerance")
    if rec.get("low_resolution_ambiguous"):
        reasons.append("insufficient_image_resolution_or_ambiguous_stem")

    gs = str(rec.get("gold_status") or "").lower()
    if gs in {"dirty_gold", "dirty_gold_quarantined", "quarantine_bad_gold", "broken_label", "abstain_gold"}:
        reasons.append(f"gold_status:{gs}")

    st = str(rec.get("status") or "").lower()
    if st in {"label_error", "env_drift", "broken_test_suite", "abstain_gold"}:
        reasons.append(f"sandbox_status:{st}")

    if rec.get("verifier_passed") is True and str(rec.get("tool_error") or "").startswith("FileNotFoundError"):
        reasons.append("agent_false_verifier_pass_on_missing_fixture")

    item = _get_item(rec)
    vtype = str(item.get("vtype") or rec.get("vtype") or "").lower()
    if vtype == "abstain_gold":
        reasons.append("abstain_or_missing_gold_type")

    gold = item.get("gold")
    if gold is not None and str(gold).strip().lower() in {"none", "n/a", "null", "nan", "unknown"}:
        reasons.append("null_or_placeholder_gold")

    md = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    _, c = _get_pass_stats(rec)
    if c == 0 and (md.get("source_gold_verified") is False or md.get("reference_correctness") is False) and not rec.get("teacher_blind_verified"):
        reasons.append("unverified_conflicting_source_gold_0ofk")

    if str(item.get("qa_pair_type") or md.get("qa_pair_type") or "").lower() == "unanswerable":
        reasons.append("unanswerable_vqa_item")

    # Cross-family student + teacher dual-fail (`both_fail`) or high evaluator disagreement
    if c == 0 and (
        rec.get("both_fail") is True
        or rec.get("teacher_passed") is False
        or rec.get("ds_passed") is False
    ):
        reasons.append("student_and_teacher_both_fail")

    if rec.get("teacher_gold_conflict") is True or float(rec.get("judge_disagreement_score") or 0.0) >= 0.5:
        reasons.append("high_teacher_or_judge_disagreement")

    return reasons


# ---------------------------------------------------------------------------
# Axis 1 Independent Multi-Label Capability Detectors (`C1..C6`)
# ---------------------------------------------------------------------------
def _detect_numeric_or_format_contract_drift(rec: dict[str, Any], item: dict[str, Any]) -> tuple[bool, str]:
    """Detect missing box delimiter, sign flip, unit-prefix factor (`10^k`, `2*pi`), or rounding drift."""
    preds = rec.get("preds")
    if isinstance(preds, list) and preds:
        non_empty = [str(p).strip() for p in preds if str(p).strip()]
        if not non_empty and not _is_truncated(rec):
            return True, "clean_stop_missing_boxed_or_final_delimiter"

        gold_raw = str(item.get("gold") or "").strip().replace("$", "").replace(",", "")
        if SIMPLE_NUM_RE.match(gold_raw):
            gv = float(gold_raw)
            if gv != 0.0:
                for p in non_empty:
                    p_clean = p.replace("$", "").replace(",", "").replace("%", "").strip()
                    if SIMPLE_NUM_RE.match(p_clean):
                        pv = float(p_clean)
                        if pv == 0.0:
                            continue
                        ratio = abs(pv / gv)
                        near_ratios = (
                            2.0, 0.5, 10.0, 0.1, 100.0, 0.01, 1000.0, 0.001,
                            2.0 * math.pi, 1.0 / (2.0 * math.pi),
                        )
                        if pv * gv < 0 and abs(abs(pv) - abs(gv)) <= 0.05 * abs(gv):
                            return True, "open_short_answer_sign_flip_drift"
                        if any(abs(ratio - nr) <= 0.03 * nr for nr in near_ratios):
                            return True, "open_short_answer_unit_or_factor_drift"
                        if 0.02 < abs(pv - gv) / abs(gv) <= 0.12:
                            return True, "open_short_answer_rounding_precision_drift"
    return False, ""


def _detect_c1_perception(rec: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, int, str]:
    if rec.get("text_shortcut") is True or str(rec.get("drop_reason") or "") == "dropped_text_shortcut":
        return True, 98, "vision_blind_text_shortcut_solvable"
    if ctx["is_clean_mastered"]:
        return False, 0, ""

    dom = ctx["domain"]
    c, k, rtok = ctx["c"], ctx["k"], ctx["rtok"]
    stderr = ctx["stderr"]

    if dom == "agent" and (rec.get("ignored_tool_stderr") or rec.get("ignored_render_clip")):
        return True, 94, "agent_ignored_tool_stderr_or_render_clip"
    if dom == "code" and (rec.get("missed_helper_context") or "FileNotFoundError" in stderr):
        return True, 91, "code_missed_prompt_helper_or_io_context"
    if rec.get("missed_prompt_context"):
        return True, 90, "missed_long_prompt_constraint"

    if ctx["is_mm"] and c < k:
        if rec.get("axis_misread"):
            return True, 96, "vision_axis_scale_or_legend_misread"
        if rtok < 6000.0 and not ctx["trunc"]:
            return True, 95, "multimodal_lazy_visual_reading_underthink"
        if c == 0:
            return True, 84, "multimodal_diagram_or_multi_figure_grounding_gap"
        return True, 78, "multimodal_zpd_visual_reading_variance"
    return False, 0, ""


def _detect_c2_knowledge(rec: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, int, str]:
    if ctx["is_clean_mastered"] or ctx["is_shortcut"]:
        return False, 0, ""

    dom = ctx["domain"]
    c, rtok, trunc = ctx["c"], ctx["rtok"], ctx["trunc"]
    stderr = ctx["stderr"]
    item = ctx["item"]

    if str(rec.get("band") or "") == "diagnose_mcq_chance" or (rec.get("above_chance") is False and c > 0):
        return True, 90, "mcq_at_random_chance_domain_blindspot"
    if rec.get("unknown_symbol") or (
        ctx["is_mm"] and c == 0 and str(rec.get("pool") or "") in {"omnimed", "pathvqa_rich", "music_theory"} and rtok < 3500.0
    ):
        return True, 92, "unrecognized_domain_or_diagram_symbol"
    if dom == "agent" and (rec.get("unknown_tool_or_flag") or API_ERR_RE.search(stderr)):
        return True, 89, "agent_unknown_cli_flag_or_tool_schema"
    if dom == "code" and c == 0 and API_ERR_RE.search(stderr):
        return True, 86, "scientific_library_api_convention_gap"
    if dom == "hle" and not ctx["is_mm"] and c == 0 and not trunc and not ctx["has_drift"]:
        if rtok < 5000.0:
            return True, 93, "fast_0ofk_phd_domain_concept_unknown"
        if str(rec.get("track") or item.get("vtype") or "") == "atomic_rubric" and rtok < 12000.0:
            return True, 83, "domain_mechanism_or_terminology_rubric_gap"
    return False, 0, ""


def _detect_c3_formalization(rec: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, int, str]:
    if ctx["is_clean_mastered"] or ctx["is_shortcut"]:
        return False, 0, ""

    dom = ctx["domain"]
    c, k, rtok, trunc = ctx["c"], ctx["k"], ctx["rtok"], ctx["trunc"]
    status, stderr = ctx["status"], ctx["stderr"]

    if dom == "code" and c < k:
        if status == "timeout":
            return True, 93, "code_algorithmic_complexity_decomposition_timeout"
        if SHAPE_OR_RUNTIME_RE.search(stderr):
            return True, 87, "code_tensor_shape_or_state_space_formulation_mismatch"
        if trunc and c == 0:
            return True, 85, "code_unconverged_algorithmic_design_loop"
        if c == 0 and not API_ERR_RE.search(stderr) and not status.startswith("missing_symbols") and status != "syntax_error":
            return True, 88, "code_governing_formula_or_algorithm_skeleton_error"

    if dom == "agent" and c == 0:
        if not (rec.get("malformed_tool_json") or rec.get("dangling_tool_call") or rec.get("ignored_tool_stderr") or rec.get("unknown_tool_or_flag")):
            return True, 89, "agent_fault_localization_or_plan_decomposition_error"

    if dom in ("hle", "vision") and c == 0:
        slice_tag = str(rec.get("slice") or "")
        if trunc:
            return True, 86, "unconverged_problem_formulation_truncation"
        if not ctx["is_mm"] and rtok >= 15000.0 and not ctx["has_drift"]:
            return True, 91, "multistep_governing_equation_or_model_formulation_break"
        if not ctx["is_mm"] and rtok >= 12000.0 and not ctx["has_drift"]:
            return True, 88, "multistep_governing_equation_or_model_formulation_break"
        if ctx["is_mm"] and rtok >= 6000.0 and not ctx["has_drift"]:
            return True, 86, "visual_spatial_or_multicurve_model_formulation_error"
        if ("open_rubric" in slice_tag or "graduate" in slice_tag) and rtok >= 5000.0 and not ctx["has_drift"]:
            return True, 85, "graduate_system_modeling_decomposition_gap"

    return False, 0, ""


def _detect_c4_reasoning_precision(rec: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, int, str]:
    if ctx["is_clean_mastered"] or ctx["is_shortcut"]:
        return False, 0, ""

    dom = ctx["domain"]
    c, k, rtok, trunc = ctx["c"], ctx["k"], ctx["rtok"], ctx["trunc"]
    status, stderr = ctx["status"], ctx["stderr"]

    # Mastered k/k bloated CoT (>25K rtok): over-verification quantitative precision drag
    if c == k and c > 0 and rtok > ctx["overthink_thresh"]:
        return True, 84, "mastered_k_of_k_bloated_quantitative_recheck_over_25k"

    if ctx["has_drift"] and ctx["drift_l2"] != "clean_stop_missing_boxed_or_final_delimiter":
        return True, 91, ctx["drift_l2"]

    if dom == "code" and c < k:
        if rec.get("numeric_scale_drift") or ("AssertionError" in stderr and NUMERIC_SCALE_HINT_RE.search(stderr)):
            return True, 90, "code_numeric_scaling_factor_or_sign_invariant_drift"
        if status == "nan_inf_stdout":
            return True, 86, "code_numerical_instability_nan_or_inf"
        if "AssertionError" in stderr or (0 < c < k):
            return True, 83, "code_quantitative_assertion_or_boundary_precision_slip"

    if dom in ("hle", "vision") and c < k:
        if 0 < c < k:
            return True, 89, "pass_k_stochastic_multihop_derivation_variance"
        if trunc:
            return True, 84, "multihop_algebraic_or_unit_rumination_loop"
        if (not ctx["is_mm"] and rtok >= 5000.0) or (ctx["is_mm"] and rtok >= 6000.0):
            return True, 90, "multihop_symbolic_or_quantitative_derivation_slip"

    return False, 0, ""


def _detect_c5_implementation(rec: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, int, str]:
    if ctx["is_clean_mastered"] or ctx["is_shortcut"]:
        return False, 0, ""

    dom = ctx["domain"]
    c, k, trunc = ctx["c"], ctx["k"], ctx["trunc"]
    status, stderr = ctx["status"], ctx["stderr"]

    if dom == "code" and c < k:
        if API_ERR_RE.search(stderr):
            return True, 95, "code_library_api_or_kwarg_hallucination"
        if SHAPE_OR_RUNTIME_RE.search(stderr):
            return True, 93, "code_array_broadcast_shape_or_runtime_exception"
        if status == "timeout":
            return True, 88, "code_inefficient_loop_complexity_timeout"
        if status == "no_code" or (trunc and status in {"no_code", "syntax_error", ""}):
            return True, 84, "code_truncated_before_executable_emission"
        if status == "syntax_error":
            return True, 86, "code_syntax_translation_failure"
        return True, 91, "code_executable_algorithm_implementation_bug"

    if dom == "agent" and c < k and (rec.get("tool_error") or API_ERR_RE.search(stderr)):
        return True, 85, "agent_command_or_patch_execution_error"

    return False, 0, ""


def _detect_c6_compliance_calibration(rec: dict[str, Any], ctx: dict[str, Any]) -> tuple[bool, int, str]:
    if ctx["is_clean_mastered"] or ctx["is_shortcut"]:
        return False, 0, ""

    dom = ctx["domain"]
    c, k, rtok, trunc = ctx["c"], ctx["k"], ctx["rtok"], ctx["trunc"]
    status = ctx["status"]

    if dom == "code" and c < k:
        if status.startswith("missing_symbols"):
            return True, 96, "code_missing_symbol_or_signature_contract_mismatch"
        if status == "syntax_error" and not trunc:
            return True, 92, "code_untruncated_fence_or_syntax_contract_violation"
        if status == "nan_inf_stdout":
            return True, 90, "code_nan_inf_stdout_contract_violation"
        if status == "no_code" or trunc:
            return True, 88, "code_token_budget_non_termination_no_final_code"

    if dom == "agent" and c < k:
        if rec.get("malformed_tool_json") or rec.get("dangling_tool_call"):
            return True, 95, "agent_malformed_tool_json_or_schema_violation"
        if int(rec.get("identical_tool_retry_count") or rec.get("tool_retry_count") or 0) >= 3 or trunc:
            return True, 93, "agent_uncalibrated_tool_retry_or_budget_exhaustion"

    if dom == "vision" and (rec.get("missing_export_button") or rec.get("contract_drift")):
        return True, 94, "vision_3d_missing_export_or_output_contract"

    if ctx["has_drift"]:
        if ctx["drift_l2"] == "clean_stop_missing_boxed_or_final_delimiter":
            return True, 95, "clean_stop_missing_boxed_or_final_delimiter"
        return True, 83, "open_short_answer_box_unit_or_precision_format_drift"

    if trunc and c == 0:
        return True, 87, "max_token_budget_exhaustion_without_boxed_conclusion"

    if c == k and c > 0 and rtok > ctx["overthink_thresh"]:
        return True, 82, "uncalibrated_stopping_bloated_cot_over_25k"

    return False, 0, ""


CAPABILITY_DETECTORS: dict[str, Callable[[dict[str, Any], dict[str, Any]], tuple[bool, int, str]]] = {
    "C1_perception_and_grounding": _detect_c1_perception,
    "C2_domain_knowledge": _detect_c2_knowledge,
    "C3_formalization_and_decomposition": _detect_c3_formalization,
    "C4_reasoning_and_quantitative_precision": _detect_c4_reasoning_precision,
    "C5_executable_implementation": _detect_c5_implementation,
    "C6_compliance_and_calibration": _detect_c6_compliance_calibration,
}

# Explicit `l2_symptom` override support for upstream pipelines
EXPLICIT_L2_TO_COORDS: dict[str, tuple[list[str], str]] = {
    "broken_label_py": ([], "M4_benchmark_defect"),
    "tight_tolerance": ([], "M4_benchmark_defect"),
    "low_image_resolution": ([], "M4_benchmark_defect"),
    "dirty_community_gold": ([], "M4_benchmark_defect"),
    "env_api_drift": ([], "M4_benchmark_defect"),
    "judge_false_negative": ([], "M4_benchmark_defect"),
    "vision_lazy_reading_underthink": (["C1_perception_and_grounding"], "M1_single_axis_deficit"),
    "blind_text_shortcut": (["C1_perception_and_grounding"], "M1_single_axis_deficit"),
    "axis_scale_misread": (["C1_perception_and_grounding", "C4_reasoning_and_quantitative_precision"], "M2_multi_capability_coordination"),
    "missed_prompt_context": (["C1_perception_and_grounding"], "M1_single_axis_deficit"),
    "agent_ignored_tool_stderr": (["C1_perception_and_grounding"], "M1_single_axis_deficit"),
    "phd_domain_concept_unknown": (["C2_domain_knowledge"], "M1_single_axis_deficit"),
    "api_kwarg_hallucination": (["C5_executable_implementation", "C2_domain_knowledge"], "M2_multi_capability_coordination"),
    "unrecognized_diagram_symbol": (["C2_domain_knowledge", "C1_perception_and_grounding"], "M2_multi_capability_coordination"),
    "unknown_tool_schema": (["C2_domain_knowledge"], "M1_single_axis_deficit"),
    "formula_algorithmic_logic_error": (["C3_formalization_and_decomposition", "C5_executable_implementation"], "M2_multi_capability_coordination"),
    "shape_or_runtime_exception": (["C5_executable_implementation", "C3_formalization_and_decomposition"], "M2_multi_capability_coordination"),
    "complexity_timeout": (["C3_formalization_and_decomposition", "C5_executable_implementation"], "M2_multi_capability_coordination"),
    "algebraic_or_causal_chain_slip": (["C4_reasoning_and_quantitative_precision", "C3_formalization_and_decomposition"], "M2_multi_capability_coordination"),
    "spatial_3view_or_topology_error": (["C1_perception_and_grounding", "C3_formalization_and_decomposition"], "M2_multi_capability_coordination"),
    "numeric_offset_or_scaling_factor": (["C4_reasoning_and_quantitative_precision", "C6_compliance_and_calibration"], "M2_multi_capability_coordination"),
    "signature_or_return_contract_mismatch": (["C6_compliance_and_calibration"], "M1_single_axis_deficit"),
    "unit_sign_rounding_or_box_drift": (["C4_reasoning_and_quantitative_precision", "C6_compliance_and_calibration"], "M2_multi_capability_coordination"),
    "missing_3d_export_contract": (["C6_compliance_and_calibration"], "M1_single_axis_deficit"),
    "malformed_tool_call_json": (["C6_compliance_and_calibration"], "M1_single_axis_deficit"),
    "max_token_rumination_truncation": (["C4_reasoning_and_quantitative_precision", "C6_compliance_and_calibration"], "M3_reasoning_drift_overthinking"),
    "mastered_bloated_cot_over_25k": (["C4_reasoning_and_quantitative_precision", "C6_compliance_and_calibration"], "M3_reasoning_drift_overthinking"),
    "agent_same_tool_retry_loop": (["C6_compliance_and_calibration", "C3_formalization_and_decomposition"], "M3_reasoning_drift_overthinking"),
    "fragile_pass_k_boundary": (["C4_reasoning_and_quantitative_precision"], "M1_single_axis_deficit"),
    "mastered_fast_clean_anchor": ([], "M0_mastered_clean"),
}


def _map_to_legacy_b_bucket(
    primary_cap: str,
    mechanism_tag: str,
    competence_band: str,
) -> str:
    """Deterministic compatibility bridge back to legacy `B1..B7 + B0` labels."""
    if mechanism_tag == "M4_benchmark_defect":
        return "B1_benchmark_and_gold_noise"
    if mechanism_tag == "M0_mastered_clean":
        return "B0_mastered_anchor"
    if competence_band == "1_to_k_minus_1":
        return "B7_stochastic_fragility_boundary_zpd"
    if mechanism_tag == "M3_reasoning_drift_overthinking":
        return "B6_metacognitive_overthinking_and_loop"
    if primary_cap == "C1_perception_and_grounding":
        return "B2_perception_and_grounding_deficit"
    if primary_cap == "C2_domain_knowledge":
        return "B3_parametric_knowledge_and_api_gap"
    if primary_cap == "C6_compliance_and_calibration":
        return "B5_invariant_precision_and_contract_drift"
    if primary_cap == "C5_executable_implementation":
        return "B4_multihop_reasoning_and_logic_break"
    return "B4_multihop_reasoning_and_logic_break"


# ---------------------------------------------------------------------------
# Core 3-Axis Multi-Label Classifier (Order-Invariant!)
# ---------------------------------------------------------------------------
def classify_record(
    rec: dict[str, Any],
    *,
    domain: str = "auto",
    eval_order: list[str] | tuple[str, ...] | None = None,
    overthink_rtok_thresh: float = 25000.0,
) -> dict[str, Any]:
    """Classify an evaluation item into the 3-Axis Multi-Label Coordinate System."""
    eff_domain = detect_domain(rec) if domain == "auto" else domain
    if eff_domain not in {"code", "vision", "hle", "agent"}:
        raise ValueError(f"Unsupported domain adapter: {domain!r}")

    item = _get_item(rec)
    uid = _get_item_id(rec)
    k, c = _get_pass_stats(rec)
    comp_band = _get_competence_band(k, c)
    rtok = _get_rtok(rec)
    trunc = _is_truncated(rec)
    unified_subj = infer_unified_subject(rec, eff_domain)
    mod_form = infer_modality_form(rec, eff_domain)
    is_mm = mod_form in {"single_image", "multi_image_chart_formula"}

    # Check explicit `l2_symptom` override first
    explicit_l2 = str(rec.get("l2_symptom") or "").strip()
    if explicit_l2 and explicit_l2 in EXPLICIT_L2_TO_COORDS:
        caps, mech = EXPLICIT_L2_TO_COORDS[explicit_l2]
        prim = caps[0] if caps else ("QUARANTINED_M4_DEFECT" if mech == "M4_benchmark_defect" else "NONE_MASTERED")
        sec = caps[1:] if len(caps) > 1 else []
        legacy_b = _map_to_legacy_b_bucket(prim, mech, comp_band)
        return {
            "id": uid,
            "domain_adapter": eff_domain,
            "unified_subject": unified_subj,
            "modality_form": mod_form,
            "competence_band": comp_band,
            "k": k,
            "pass_count": c,
            "avg_rtok": round(rtok, 1),
            "truncated": trunc,
            "capabilities": list(caps),
            "primary_capability": prim,
            "secondary_capabilities": sec,
            "mechanism_tag": mech,
            "l2_symptom": explicit_l2,
            "l2_symptoms": [explicit_l2],
            "action": MECHANISM_ACTION_MAP[mech] if mech in ("M4_benchmark_defect", "M3_reasoning_drift_overthinking", "M0_mastered_clean") else CAPABILITY_ACTION_MAP.get(prim, MECHANISM_ACTION_MAP[mech]),
            "l1_bucket": legacy_b,
            "defect_reasons": ["explicit_l2_defect"] if mech == "M4_benchmark_defect" else [],
            "waterfall_first_capability": caps[0] if caps else prim,
        }

    # Step 1: Axis 3 `M4_benchmark_defect` Physical Quarantine Gate (never pollutes C1..C6!)
    defect_reasons = detect_benchmark_defect_reasons(rec)
    if defect_reasons:
        return {
            "id": uid,
            "domain_adapter": eff_domain,
            "unified_subject": unified_subj,
            "modality_form": mod_form,
            "competence_band": comp_band,
            "k": k,
            "pass_count": c,
            "avg_rtok": round(rtok, 1),
            "truncated": trunc,
            "capabilities": [],
            "primary_capability": "QUARANTINED_M4_DEFECT",
            "secondary_capabilities": [],
            "mechanism_tag": "M4_benchmark_defect",
            "l2_symptom": defect_reasons[0],
            "l2_symptoms": defect_reasons,
            "action": MECHANISM_ACTION_MAP["M4_benchmark_defect"],
            "l1_bucket": "B1_benchmark_and_gold_noise",
            "defect_reasons": defect_reasons,
            "waterfall_first_capability": "QUARANTINED_M4_DEFECT",
        }

    is_shortcut = bool(rec.get("text_shortcut") is True or str(rec.get("drop_reason") or "") == "dropped_text_shortcut")
    is_chance_mcq = bool(
        str(rec.get("band") or "") == "diagnose_mcq_chance" or (rec.get("above_chance") is False and c > 0)
    )
    is_clean_mastered = bool(c == k and c > 0 and rtok <= overthink_rtok_thresh and not is_shortcut and not is_chance_mcq)

    # Step 2: Clean Fast Mastered `k/k` Anchor (`M0_mastered_clean`)
    if is_clean_mastered:
        return {
            "id": uid,
            "domain_adapter": eff_domain,
            "unified_subject": unified_subj,
            "modality_form": mod_form,
            "competence_band": comp_band,
            "k": k,
            "pass_count": c,
            "avg_rtok": round(rtok, 1),
            "truncated": trunc,
            "capabilities": [],
            "primary_capability": "NONE_MASTERED",
            "secondary_capabilities": [],
            "mechanism_tag": "M0_mastered_clean",
            "l2_symptom": "mastered_fast_clean_k_of_k_anchor",
            "l2_symptoms": ["mastered_fast_clean_k_of_k_anchor"],
            "action": MECHANISM_ACTION_MAP["M0_mastered_clean"],
            "l1_bucket": "B0_mastered_anchor",
            "defect_reasons": [],
            "waterfall_first_capability": "NONE_MASTERED",
        }

    # Step 3: Independent Parallel Evaluation of `C1..C6` (Order-Invariant!)
    has_drift, drift_l2 = _detect_numeric_or_format_contract_drift(rec, item) if eff_domain in ("hle", "vision") and c == 0 else (False, "")
    raw_status = rec.get("status") if rec.get("status") is not None else _find_prefixed_field(rec, ("_status",))
    raw_stderr = rec.get("stderr") or rec.get("tool_error") or _find_prefixed_field(rec, ("_stderr",)) or ""
    ctx = {
        "domain": eff_domain,
        "item": item,
        "k": k,
        "c": c,
        "rtok": rtok,
        "trunc": trunc,
        "is_mm": is_mm,
        "is_shortcut": is_shortcut,
        "is_clean_mastered": False,
        "status": str(raw_status or "").lower(),
        "stderr": str(raw_stderr),
        "has_drift": has_drift,
        "drift_l2": drift_l2,
        "overthink_thresh": overthink_rtok_thresh,
    }

    order_to_run = list(eval_order) if eval_order is not None else CAPABILITY_ORDER
    hits_in_eval_order: list[tuple[str, int, str]] = []
    for cap in order_to_run:
        trig, score, l2 = CAPABILITY_DETECTORS[cap](rec, ctx)
        if trig:
            hits_in_eval_order.append((cap, score, l2))

    if not hits_in_eval_order:
        # Fallback safety net so every non-mastered item receives at least one atomic capability
        fallback_cap = "C5_executable_implementation" if eff_domain == "code" else "C4_reasoning_and_quantitative_precision"
        hits_in_eval_order.append((fallback_cap, 80, f"{eff_domain}_general_reasoning_deficit"))

    # Note what a naive order-dependent single-label `if/elif` waterfall would have picked!
    waterfall_first_cap = hits_in_eval_order[0][0]

    # Order-invariant sorting by `(detector_score, intrinsic_capability_priority, canonical_name)`
    ranked_hits = sorted(
        hits_in_eval_order,
        key=lambda t: (-t[1], -CAPABILITY_PRIORITY[t[0]], t[0]),
    )
    caps_sorted = [t[0] for t in ranked_hits]
    l2_list = [t[2] for t in ranked_hits if t[2]]
    primary_cap = caps_sorted[0]
    secondary_caps = caps_sorted[1:]

    # Step 4: Axis 3 Failure Mechanism Classification (`M1..M3`)
    retry_cnt = int(rec.get("identical_tool_retry_count") or rec.get("tool_retry_count") or 0)
    is_overthinking_m3 = bool(
        (trunc and c == 0)
        or (c == k and c > 0 and rtok > overthink_rtok_thresh)
        or retry_cnt >= 3
        or (0 < c < k and int(rec.get("truncation_count") or 0) >= max(1, k - c))
    )
    if is_overthinking_m3:
        mech_tag = "M3_reasoning_drift_overthinking"
    elif len(caps_sorted) >= 2:
        mech_tag = "M2_multi_capability_coordination"
    else:
        mech_tag = "M1_single_axis_deficit"

    # Prescription routing combining Axis 1 + Axis 3 + Competence Band
    if comp_band == "1_to_k_minus_1":
        action = (
            "zero_overlap_50_50_onpolicy_sft_rlvr_plus_stop_dpo"
            if mech_tag == "M3_reasoning_drift_overthinking"
            else f"zero_overlap_50_50_zpd_sft_rlvr_targeting_{primary_cap[:2]}"
        )
    elif mech_tag == "M3_reasoning_drift_overthinking":
        action = MECHANISM_ACTION_MAP["M3_reasoning_drift_overthinking"]
    elif mech_tag == "M2_multi_capability_coordination":
        action = f"composite_arm_a_v2_scaffold_sft ({'+'.join(c[:2] for c in caps_sorted[:3])})"
    else:
        action = CAPABILITY_ACTION_MAP[primary_cap]

    legacy_b = _map_to_legacy_b_bucket(primary_cap, mech_tag, comp_band)
    if legacy_b == "B4_multihop_reasoning_and_logic_break" and eff_domain == "code" and API_ERR_RE.search(ctx["stderr"]):
        legacy_b = "B3_parametric_knowledge_and_api_gap"

    return {
        "id": uid,
        "domain_adapter": eff_domain,
        "unified_subject": unified_subj,
        "modality_form": mod_form,
        "competence_band": comp_band,
        "k": k,
        "pass_count": c,
        "avg_rtok": round(rtok, 1),
        "truncated": trunc,
        "capabilities": caps_sorted,
        "primary_capability": primary_cap,
        "secondary_capabilities": secondary_caps,
        "mechanism_tag": mech_tag,
        "l2_symptom": l2_list[0] if l2_list else "unspecified_deficit",
        "l2_symptoms": l2_list,
        "action": action,
        "l1_bucket": legacy_b,
        "defect_reasons": [],
        "waterfall_first_capability": waterfall_first_cap,
    }


def merge_rollout_metadata(
    graded_records: list[dict[str, Any]],
    rollout_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join `finish_reason`, `reasoning_tokens`, and code/domain cues onto `graded_details` by ID/UUID."""
    by_key: dict[str, dict[str, Any]] = {}
    for r in rollout_records:
        for k in ("uuid", "id", "synth_id", "problem_id"):
            if r.get(k) is not None and str(r[k]).strip():
                by_key[str(r[k]).strip()] = r
    merged: list[dict[str, Any]] = []
    for g in graded_records:
        rec = dict(g)
        match = None
        for k in ("uuid", "id", "synth_id", "problem_id"):
            if rec.get(k) is not None and str(rec[k]).strip() in by_key:
                match = by_key[str(rec[k]).strip()]
                break
        if match is not None:
            for copy_k in ("finish_reason", "reasoning_tokens", "completion_tokens", "prompt_tokens", "track", "domain", "candidate_code"):
                if rec.get(copy_k) is None and match.get(copy_k) is not None:
                    rec[copy_k] = match[copy_k]
            if "avg_rtok" not in rec and isinstance(match.get("reasoning_tokens"), (int, float)):
                rec["avg_rtok"] = float(match["reasoning_tokens"])
        merged.append(rec)
    return merged


# ---------------------------------------------------------------------------
# 4 Cheap Reliability Audits (Co-occurrence, Order-Stability, Kappa, Defect Queue)
# ---------------------------------------------------------------------------
def compute_cooccurrence_matrix(verdicts: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Compute symmetric `6 × 6` multi-label co-occurrence matrix `C_i × C_j`."""
    mat: dict[str, dict[str, int]] = {
        ci: {cj: 0 for cj in CAPABILITY_ORDER}
        for ci in CAPABILITY_ORDER
    }
    for v in verdicts:
        caps = [c for c in v.get("capabilities", []) if c in mat]
        for ci in caps:
            for cj in caps:
                mat[ci][cj] += 1
    return mat


def check_order_stability(
    records_with_domains: list[tuple[str, dict[str, Any]]],
    *,
    n_random_perms: int = 12,
    max_allowed_drift_pp: float = 5.0,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Permute/reverse `C1..C6` evaluation order and assert `max_bucket_drift_pp <= 5.0`."""
    n = max(1, len(records_with_domains))
    rng = random.Random(seed)
    orders: list[tuple[str, list[str]]] = [
        ("canonical_C1_to_C6", list(CAPABILITY_ORDER)),
        ("reversed_C6_to_C1", list(reversed(CAPABILITY_ORDER))),
    ]
    for idx in range(n_random_perms):
        perm = list(CAPABILITY_ORDER)
        rng.shuffle(perm)
        orders.append((f"perm_{idx + 1:02d}", perm))

    base_verdicts = [classify_record(r, domain=d, eval_order=orders[0][1]) for d, r in records_with_domains]
    base_multi = Counter(c for v in base_verdicts for c in v["capabilities"])
    base_prim = Counter(v["primary_capability"] for v in base_verdicts if v["primary_capability"] in CAPABILITY_ORDER)
    base_wfall = Counter(v["waterfall_first_capability"] for v in base_verdicts if v["waterfall_first_capability"] in CAPABILITY_ORDER)

    max_multilabel_drift_pp = 0.0
    max_primary_drift_pp = 0.0
    naive_waterfall_max_drift_pp = 0.0
    item_level_mismatches = 0

    for _, perm in orders[1:]:
        perm_verdicts = [classify_record(r, domain=d, eval_order=perm) for d, r in records_with_domains]
        p_multi = Counter(c for v in perm_verdicts for c in v["capabilities"])
        p_prim = Counter(v["primary_capability"] for v in perm_verdicts if v["primary_capability"] in CAPABILITY_ORDER)
        p_wfall = Counter(v["waterfall_first_capability"] for v in perm_verdicts if v["waterfall_first_capability"] in CAPABILITY_ORDER)

        for cap in CAPABILITY_ORDER:
            d_m = abs(p_multi[cap] - base_multi[cap]) * 100.0 / n
            d_p = abs(p_prim[cap] - base_prim[cap]) * 100.0 / n
            d_w = abs(p_wfall[cap] - base_wfall[cap]) * 100.0 / n
            max_multilabel_drift_pp = max(max_multilabel_drift_pp, d_m)
            max_primary_drift_pp = max(max_primary_drift_pp, d_p)
            naive_waterfall_max_drift_pp = max(naive_waterfall_max_drift_pp, d_w)

        for bv, pv in zip(base_verdicts, perm_verdicts):
            if bv["capabilities"] != pv["capabilities"] or bv["primary_capability"] != pv["primary_capability"]:
                item_level_mismatches += 1

    max_drift = max(max_multilabel_drift_pp, max_primary_drift_pp)
    return {
        "items_tested": len(records_with_domains),
        "permutations_tested": len(orders),
        "max_multilabel_bucket_drift_pp": round(max_multilabel_drift_pp, 4),
        "max_primary_bucket_drift_pp": round(max_primary_drift_pp, 4),
        "max_bucket_drift_pp": round(max_drift, 4),
        "item_level_mismatches": item_level_mismatches,
        "naive_single_label_waterfall_drift_pp": round(naive_waterfall_max_drift_pp, 2),
        "max_allowed_drift_pp": max_allowed_drift_pp,
        "passes_stability_gate": (max_drift <= max_allowed_drift_pp and item_level_mismatches == 0),
    }


def compute_cohens_kappa(
    annotation_rows: list[dict[str, Any]],
    *,
    min_kappa_gate: float = 0.65,
) -> dict[str, Any]:
    """Compute Cohen's kappa & multi-label Jaccard overlap between human and mapper L1 annotations."""
    pairs: list[tuple[str, str]] = []
    jaccards: list[float] = []

    for row in annotation_rows:
        h_caps_raw = row.get("human_capabilities")
        h_prim = str(
            row.get("human_primary_capability")
            or row.get("human_l1")
            or (h_caps_raw[0] if isinstance(h_caps_raw, list) and h_caps_raw else "")
        ).strip()
        if not h_prim:
            continue

        if row.get("model_primary_capability") or row.get("model_l1"):
            m_prim = str(row.get("model_primary_capability") or row.get("model_l1")).strip()
            m_caps = set(row.get("model_capabilities") or [m_prim])
        else:
            verdict = classify_record(row, domain=str(row.get("domain_adapter") or "auto"))
            m_prim = verdict["primary_capability"]
            m_caps = set(verdict["capabilities"] or [m_prim])

        pairs.append((h_prim, m_prim))
        if isinstance(h_caps_raw, list) and h_caps_raw:
            h_set = {str(x) for x in h_caps_raw}
            union = h_set | m_caps
            jaccards.append(len(h_set & m_caps) / max(1, len(union)))

    n = len(pairs)
    if n == 0:
        return {
            "n_compared": 0,
            "raw_agreement": 0.0,
            "cohens_kappa": 0.0,
            "mean_multilabel_jaccard": None,
            "min_kappa_gate": min_kappa_gate,
            "passes_kappa_gate": False,
        }

    p_o = sum(1 for h, m in pairs if h == m) / n
    h_counts = Counter(h for h, _ in pairs)
    m_counts = Counter(m for _, m in pairs)
    labels = set(h_counts) | set(m_counts)
    p_e = sum((h_counts[lbl] / n) * (m_counts[lbl] / n) for lbl in labels)
    kappa = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)

    return {
        "n_compared": n,
        "raw_agreement": round(p_o, 4),
        "expected_chance_agreement": round(p_e, 4),
        "cohens_kappa": round(kappa, 4),
        "mean_multilabel_jaccard": round(sum(jaccards) / len(jaccards), 4) if jaccards else None,
        "min_kappa_gate": min_kappa_gate,
        "passes_kappa_gate": kappa >= min_kappa_gate,
    }


def extract_defect_queue(verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract all `M4_benchmark_defect` items for physical isolation & human/teacher audit."""
    queue: list[dict[str, Any]] = []
    for v in verdicts:
        if v["mechanism_tag"] == "M4_benchmark_defect":
            queue.append({
                "id": v["id"],
                "benchmark": v.get("benchmark_label", "default"),
                "domain_adapter": v["domain_adapter"],
                "unified_subject": v["unified_subject"],
                "modality_form": v["modality_form"],
                "mechanism_tag": "M4_benchmark_defect",
                "defect_reasons": v.get("defect_reasons") or [v["l2_symptom"]],
                "quarantine_policy": "physically_isolate_never_feed_into_sft_or_rlvr",
            })
    return queue


# ---------------------------------------------------------------------------
# 3-View Checkpoint Summary & Focal-Problem Selection (`CRAFT` / `ImproveAnyTask`)
# ---------------------------------------------------------------------------
def _build_focal_cell_recipe(cap: str, subject: str, top_mechs: list[tuple[str, int]], top_l2: list[tuple[str, int]]) -> str:
    dom_mech = top_mechs[0][0] if top_mechs else "M1_single_axis_deficit"
    base_rx = CAPABILITY_ACTION_MAP[cap]
    if dom_mech == "M3_reasoning_drift_overthinking":
        return f"{base_rx} + shortest-clean CoT selection + zero-cost Stop-DPO ({subject})"
    if dom_mech == "M2_multi_capability_coordination":
        return f"Composite Pink-Elephant-free Arm A v2 4-layer clean-room SFT + 50/50 ZPD RLVR ({subject})"
    return f"{base_rx} ({subject})"


def summarize_verdicts(
    verdicts: list[dict[str, Any]],
    *,
    label: str = "all",
    top_focal_cells: int = 3,
) -> dict[str, Any]:
    total = len(verdicts)
    m4_count = sum(1 for v in verdicts if v["mechanism_tag"] == "M4_benchmark_defect")
    m0_count = sum(1 for v in verdicts if v["mechanism_tag"] == "M0_mastered_clean")
    actionable = [v for v in verdicts if v["mechanism_tag"] not in {"M4_benchmark_defect", "M0_mastered_clean"}]
    n_act = len(actionable)

    # View 1A: Multi-label & primary capability profile (`C1..C6`)
    cap_rows: list[dict[str, Any]] = []
    for cap in CAPABILITY_ORDER:
        multi_hits = [v for v in actionable if cap in v["capabilities"]]
        prim_hits = [v for v in actionable if v["primary_capability"] == cap]
        l2_counter = Counter()
        for v in multi_hits:
            idx = v["capabilities"].index(cap)
            sym = v["l2_symptoms"][idx] if idx < len(v["l2_symptoms"]) else v["l2_symptom"]
            l2_counter[sym] += 1
        cap_rows.append({
            "capability": cap,
            "multilabel_count": len(multi_hits),
            "multilabel_pct_of_total": round(100.0 * len(multi_hits) / max(1, total), 2),
            "multilabel_pct_of_actionable": round(100.0 * len(multi_hits) / max(1, n_act), 2),
            "primary_count": len(prim_hits),
            "primary_pct_of_total": round(100.0 * len(prim_hits) / max(1, total), 2),
            "top_l2_symptoms": [{"l2": k, "count": cnt} for k, cnt in l2_counter.most_common(4)],
            "automated_prescription": CAPABILITY_ACTION_MAP[cap],
            "sample_ids": [v["id"] for v in multi_hits[:5]],
        })

    # View 1B: Co-occurrence Matrix (`C_i × C_j`) & Top Co-failing Pairs
    co_mat = compute_cooccurrence_matrix(actionable)
    pair_counts: list[dict[str, Any]] = []
    for i, ci in enumerate(CAPABILITY_ORDER):
        for cj in CAPABILITY_ORDER[i + 1 :]:
            if co_mat[ci][cj] > 0:
                pair_counts.append({"pair": f"{ci} × {cj}", "count": co_mat[ci][cj]})
    pair_counts.sort(key=lambda x: (-x["count"], x["pair"]))

    # Axis 3 Mechanism & Competence Band Breakdown
    mech_counts = Counter(v["mechanism_tag"] for v in verdicts)
    mech_table = [
        {
            "mechanism_tag": m,
            "count": mech_counts[m],
            "pct_of_total": round(100.0 * mech_counts[m] / max(1, total), 2),
            "automated_prescription": MECHANISM_ACTION_MAP[m],
        }
        for m in MECHANISM_ORDER
    ]
    band_counts = Counter(v["competence_band"] for v in verdicts)
    mod_counts = Counter(v["modality_form"] for v in verdicts)
    subj_counts = Counter(v["unified_subject"] for v in verdicts)

    # View 2: `L1 × Unified Subject` Cross-Benchmark Resonance & Gap Heatmap (strictly excluding M4 & M0!)
    heatmap: dict[str, dict[str, int]] = {
        cap: {subj: 0 for subj in UNIFIED_SUBJECT_ORDER}
        for cap in CAPABILITY_ORDER
    }
    cell_items: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for v in actionable:
        subj = v["unified_subject"]
        for cap in v["capabilities"]:
            if cap in heatmap and subj in heatmap[cap]:
                heatmap[cap][subj] += 1
                cell_items[(cap, subj)].append(v)

    resonance_cells: list[dict[str, Any]] = []
    for (cap, subj), items in cell_items.items():
        benches = sorted({str(x.get("benchmark_label") or x["domain_adapter"]) for x in items})
        mods = sorted({x["modality_form"] for x in items})
        if len(benches) >= 2 or len(mods) >= 2:
            resonance_cells.append({
                "capability": cap,
                "unified_subject": subj,
                "count": len(items),
                "benchmarks": benches,
                "modalities": mods,
            })
    resonance_cells.sort(key=lambda x: (-len(x["benchmarks"]), -x["count"], x["capability"]))

    # View 3: CRAFT / ImproveAnyTask Focal-Problem Selection (Top 2–3 highest-ROI `L1 × Subject` cells)
    scored_cells: list[tuple[float, str, str, list[dict[str, Any]]]] = []
    for (cap, subj), items in cell_items.items():
        benches = {str(x.get("benchmark_label") or x["domain_adapter"]) for x in items}
        mods = {x["modality_form"] for x in items}
        deadzone_cnt = sum(1 for x in items if x["competence_band"] == "0_of_k")
        zpd_cnt = sum(1 for x in items if x["competence_band"] == "1_to_k_minus_1")
        # ROI weights high deadzone + ZPD actionable volume and rewards cross-benchmark/cross-modality transfer
        roi_score = (1.15 * deadzone_cnt + 1.00 * zpd_cnt + 0.6 * (len(items) - deadzone_cnt - zpd_cnt)) * (
            1.0 + 0.15 * max(0, len(benches) - 1) + 0.10 * max(0, len(mods) - 1)
        )
        scored_cells.append((roi_score, cap, subj, items))

    scored_cells.sort(key=lambda t: (-t[0], t[1], t[2]))
    chosen_cells: list[tuple[float, str, str, list[dict[str, Any]]]] = []
    cap_quota: Counter[str] = Counter()
    max_per_cap = 2 if top_focal_cells >= 3 else top_focal_cells
    for entry in scored_cells:
        if len(chosen_cells) >= top_focal_cells:
            break
        if cap_quota[entry[1]] >= max_per_cap:
            continue
        chosen_cells.append(entry)
        cap_quota[entry[1]] += 1
    if len(chosen_cells) < top_focal_cells:
        for entry in scored_cells:
            if entry not in chosen_cells and len(chosen_cells) < top_focal_cells:
                chosen_cells.append(entry)

    focal_selections: list[dict[str, Any]] = []
    for rank, (roi_val, cap, subj, items) in enumerate(chosen_cells, start=1):
        l2_c = Counter()
        for v in items:
            idx = v["capabilities"].index(cap)
            sym = v["l2_symptoms"][idx] if idx < len(v["l2_symptoms"]) else v["l2_symptom"]
            l2_c[sym] += 1
        mech_c = Counter(v["mechanism_tag"] for v in items).most_common(3)
        band_c = Counter(v["competence_band"] for v in items)
        top_l2 = l2_c.most_common(5)
        focal_selections.append({
            "rank": rank,
            "focal_cell": f"{cap} × {subj}",
            "capability": cap,
            "unified_subject": subj,
            "item_count": len(items),
            "pct_of_actionable": round(100.0 * len(items) / max(1, n_act), 2),
            "roi_score": round(roi_val, 2),
            "competence_band_split": dict(band_c),
            "dominant_mechanisms": [{"mechanism": m, "count": cnt} for m, cnt in mech_c],
            "l2_subclusters": [
                {
                    "l2_symptom": sym,
                    "count": cnt,
                    "share_of_cell_pct": round(100.0 * cnt / max(1, len(items)), 1),
                }
                for sym, cnt in top_l2
            ],
            "synthesis_recipe": _build_focal_cell_recipe(cap, subj, mech_c, top_l2),
            "sample_ids": [v["id"] for v in items[:5]],
        })

    # Legacy `buckets` table preserved for backward compatibility
    by_legacy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in verdicts:
        by_legacy[v["l1_bucket"]].append(v)
    legacy_buckets = [
        {
            "l1_bucket": b,
            "count": len(by_legacy[b]),
            "pct_of_total": round(100.0 * len(by_legacy[b]) / max(1, total), 2),
            "automated_prescription": L1_ACTION_MAP[b],
        }
        for b in L1_ORDER
    ]

    return {
        "taxonomy_version": "2026h2_3axis_multilabel_v2",
        "benchmark_label": label,
        "total_items": total,
        "actionable_deficit_or_overthink_items": n_act,
        "quarantined_m4_benchmark_defects": m4_count,
        "mastered_m0_clean_anchors": m0_count,
        "competence_bands": dict(band_counts),
        "axis2_modality_distribution": {m: mod_counts[m] for m in MODALITY_FORM_ORDER},
        "axis2_subject_distribution": {s: subj_counts[s] for s in UNIFIED_SUBJECT_ORDER},
        "view1_capability_profile": cap_rows,
        "view1_mechanism_profile": mech_table,
        "view1_cooccurrence_matrix": co_mat,
        "view1_top_cooccurring_pairs": pair_counts[:8],
        "view2_l1_by_subject_heatmap": heatmap,
        "view2_cross_benchmark_resonance_cells": resonance_cells[:10],
        "view3_focal_problem_selection": focal_selections,
        "buckets": legacy_buckets,
    }


def render_markdown_overview(
    overall_summary: dict[str, Any],
    per_bench_summaries: list[dict[str, Any]] | None = None,
    stability_report: dict[str, Any] | None = None,
) -> str:
    """Render the Standard 3-View Checkpoint Markdown Report."""
    lines: list[str] = [
        f"# 2026 H2 3-Axis Multi-Label Capability Overview (`{overall_summary['benchmark_label']}`)",
        "",
        f"- **Total Evaluated Items**: `{overall_summary['total_items']}` | "
        f"**Actionable Deficits (`M1..M3`)**: `{overall_summary['actionable_deficit_or_overthink_items']}` | "
        f"**Quarantined Benchmark Defects (`M4`)**: `{overall_summary['quarantined_m4_benchmark_defects']}` | "
        f"**Fast-Clean Mastered Anchors (`M0`)**: `{overall_summary['mastered_m0_clean_anchors']}`",
        f"- **Axis 2 Modality Mix**: "
        + ", ".join(f"`{k}`={v}" for k, v in overall_summary["axis2_modality_distribution"].items() if v > 0),
    ]
    if stability_report is not None:
        lines.append(
            f"- **Order-Stability Audit (`C1..C6` Permutations)**: "
            f"`max_bucket_drift_pp = {stability_report['max_bucket_drift_pp']:.2f}pp` "
            f"(`<= {stability_report['max_allowed_drift_pp']:.1f}pp` gate, PASS=`{stability_report['passes_stability_gate']}`; "
            f"eliminates `{stability_report['naive_single_label_waterfall_drift_pp']:.1f}pp` single-label waterfall drift)"
        )

    # ---------------- VIEW 1 ----------------
    lines.extend([
        "",
        "## View 1: L1 Cross-Benchmark Capability Profile & Co-occurrence Matrix (`C1..C6` + `M1..M4`)",
        "",
        "| Axis 1 Atomic Capability (`C1..C6`) | Multi-Label Hits (% Total / % Actionable) | Primary Count | Top L2 Clinical Sub-Symptoms | Automated Post-Training Prescription |",
        "| :--- | ---: | ---: | :--- | :--- |",
    ])
    for row in overall_summary["view1_capability_profile"]:
        l2_str = ", ".join(f"`{x['l2']}` ({x['count']})" for x in row["top_l2_symptoms"]) or "—"
        lines.append(
            f"| **`{row['capability']}`** | `{row['multilabel_count']}` (`{row['multilabel_pct_of_total']:.1f}%` / `{row['multilabel_pct_of_actionable']:.1f}%`) | "
            f"`{row['primary_count']}` | {l2_str} | `{row['automated_prescription']}` |"
        )

    lines.extend([
        "",
        "### Axis 3 Orthogonal Failure Mechanism Profile (`M1..M4` + `M0`)",
        "",
        "| Axis 3 Mechanism Tag | Count (% of Total) | Automated Post-Training Prescription |",
        "| :--- | ---: | :--- |",
    ])
    for m in overall_summary["view1_mechanism_profile"]:
        lines.append(
            f"| **`{m['mechanism_tag']}`** | `{m['count']}` (`{m['pct_of_total']:.1f}%`) | `{m['automated_prescription']}` |"
        )

    # 6x6 Co-occurrence Matrix
    short_caps = [c.split("_", 1)[0] for c in CAPABILITY_ORDER]
    lines.extend([
        "",
        "### Multi-Label Co-occurrence Matrix (`C_i × C_j`, diagonal = total `C_i` items)",
        "",
        "| Capability | " + " | ".join(f"`{sc}`" for sc in short_caps) + " |",
        "| :--- | " + " | ".join("---:" for _ in short_caps) + " |",
    ])
    co_mat = overall_summary["view1_cooccurrence_matrix"]
    for ci, sci in zip(CAPABILITY_ORDER, short_caps):
        vals = " | ".join(f"`{co_mat[ci][cj]}`" for cj in CAPABILITY_ORDER)
        lines.append(f"| **`{sci}`** (`{ci.split('_', 1)[1]}`) | {vals} |")

    if per_bench_summaries and len(per_bench_summaries) > 1:
        lines.extend(["", "### Per-Benchmark L1 Distribution Breakdown (Multi-Label Hits)", ""])
        bench_names = [s["benchmark_label"] for s in per_bench_summaries]
        lines.append("| L1 Capability | " + " | ".join(f"`{bn}`" for bn in bench_names) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in bench_names) + " |")
        by_b = {
            s["benchmark_label"]: {r["capability"]: r for r in s["view1_capability_profile"]}
            for s in per_bench_summaries
        }
        for cap in CAPABILITY_ORDER:
            cells = [
                f"`{by_b[bn][cap]['multilabel_count']}` (`{by_b[bn][cap]['multilabel_pct_of_total']:.1f}%`)"
                for bn in bench_names
            ]
            lines.append(f"| `{cap}` | " + " | ".join(cells) + " |")

    # ---------------- VIEW 2 ----------------
    lines.extend([
        "",
        "## View 2: `L1 × Unified Subject` Cross-Benchmark Resonance & Gap Heatmap",
        "",
        "*(Excludes `M4_benchmark_defect` & `M0_mastered_clean` so defective items never distort synthesis priority.)*",
        "",
        "| L1 Capability | " + " | ".join(f"`{s}`" for s in UNIFIED_SUBJECT_ORDER) + " | Row Total |",
        "| :--- | " + " | ".join("---:" for _ in UNIFIED_SUBJECT_ORDER) + " | ---: |",
    ])
    hm = overall_summary["view2_l1_by_subject_heatmap"]
    for cap in CAPABILITY_ORDER:
        row_vals = [hm[cap][s] for s in UNIFIED_SUBJECT_ORDER]
        lines.append(
            f"| **`{cap}`** | " + " | ".join(f"`{v}`" for v in row_vals) + f" | **`{sum(row_vals)}`** |"
        )

    res_cells = overall_summary["view2_cross_benchmark_resonance_cells"]
    if res_cells:
        lines.extend([
            "",
            "**Shared Cross-Benchmark / Cross-Modality Resonance Cells**: "
            + "; ".join(
                f"`{rc['capability'].split('_', 1)[0]} × {rc['unified_subject']}` (`n={rc['count']}`, modalities={rc['modalities']})"
                for rc in res_cells[:5]
            ),
        ])

    # ---------------- VIEW 3 ----------------
    lines.extend([
        "",
        "## View 3: Focal-Problem Selection (`CRAFT` / `ImproveAnyTask` Top-ROI Cells -> L2 Drilldown)",
        "",
    ])
    for fc in overall_summary["view3_focal_problem_selection"]:
        lines.append(
            f"### Focal Target #{fc['rank']}: `{fc['focal_cell']}` "
            f"(`n={fc['item_count']}`, `{fc['pct_of_actionable']:.1f}%` of actionable, `ROI={fc['roi_score']}`)"
        )
        lines.append(
            f"- **Competence Split**: `{fc['competence_band_split']}` | "
            f"**Dominant Mechanisms**: "
            + ", ".join(f"`{m['mechanism']}` ({m['count']})" for m in fc["dominant_mechanisms"])
        )
        lines.append(
            "- **L2 Clinical Sub-Clusters**: "
            + ", ".join(
                f"`{sub['l2_symptom']}` (`{sub['count']}`, `{sub['share_of_cell_pct']}%`)"
                for sub in fc["l2_subclusters"]
            )
        )
        lines.append(f"- **Actionable Synthesis & Routing Recipe**: `{fc['synthesis_recipe']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Built-In Self-Test Across All 4 Domains + All 4 Reliability Audits
# ---------------------------------------------------------------------------
def _selftest_fixtures() -> list[tuple[str, dict[str, Any], str, str]]:
    return [
        # M4 Benchmark Defects (physically isolated, 0 capabilities polluted)
        ("hle", {"uuid": "t_m4_gold", "domain": "Physics", "k": 4, "pass_count": 0, "item": {"gold": "42", "metadata": {"source_gold_verified": False}}}, "QUARANTINED_M4_DEFECT", "M4_benchmark_defect"),
        ("agent", {"uuid": "t_m4_ag", "passed": False, "verifier_passed": True, "tool_error": "FileNotFoundError: missing fixture"}, "QUARANTINED_M4_DEFECT", "M4_benchmark_defect"),
        ("code", {"uuid": "t_m4_both", "verify_mode": "executable_assert", "passed": False, "teacher_passed": False, "status": "failed"}, "QUARANTINED_M4_DEFECT", "M4_benchmark_defect"),
        # C1 Perception & Grounding
        ("vision", {"uuid": "t_c1_sc", "domain": "Physics", "k": 4, "pass_count": 4, "text_shortcut": True}, "C1_perception_and_grounding", "M1_single_axis_deficit"),
        ("hle", {"uuid": "t_c1_mm", "domain": "CS/AI", "is_multimodal": True, "k": 4, "pass_count": 0, "avg_rtok": 2800, "truncation_count": 0, "preds": ["A"]}, "C1_perception_and_grounding", "M1_single_axis_deficit"),
        ("agent", {"uuid": "t_c1_ag", "passed": False, "ignored_tool_stderr": True}, "C1_perception_and_grounding", "M1_single_axis_deficit"),
        # C2 Domain Knowledge
        ("hle", {"uuid": "t_c2_hl", "domain": "Biology/Medicine", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 3100, "truncation_count": 0, "preds": ["wrong"]}, "C2_domain_knowledge", "M1_single_axis_deficit"),
        # C3 Formalization + C5 Implementation (Multi-label M2!)
        ("code", {"uuid": "t_c3c5_cd", "id": "sevol_0866_physi", "verify_mode": "executable_assert", "passed": False, "status": "failed", "stderr": "ValueError: operands could not be broadcast together with shapes (40,9) (40,51)"}, "C5_executable_implementation", "M2_multi_capability_coordination"),
        # C4 Reasoning & Quantitative Precision (+ C3 primary on deep >=15K modeling break)
        ("hle", {"uuid": "t_c4_hl", "domain": "Chemistry", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 9500, "truncation_count": 0, "preds": ["x^3 + 1"], "item": {"gold": "x^2 - 1"}}, "C4_reasoning_and_quantitative_precision", "M1_single_axis_deficit"),
        ("hle", {"uuid": "t_c3_deep", "domain": "Physics", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 18500, "truncation_count": 0, "preds": ["x^3 + 1"], "item": {"gold": "x^2 - 1"}}, "C3_formalization_and_decomposition", "M2_multi_capability_coordination"),
        ("hle", {"uuid": "t_c4_zpd", "domain": "Humanities/Social Science", "is_multimodal": False, "k": 4, "pass_count": 2, "avg_rtok": 14000}, "C4_reasoning_and_quantitative_precision", "M1_single_axis_deficit"),
        # C5 Executable Implementation (+ C2 API convention)
        ("code", {"uuid": "t_c5_api", "id": "srepo_1950_scipy", "verify_mode": "executable_assert", "passed": False, "status": "failed", "stderr": "TypeError: expm() got an unexpected keyword argument 'check_finite'"}, "C5_executable_implementation", "M2_multi_capability_coordination"),
        # C6 Compliance & Calibration
        ("code", {"uuid": "t_c6_sig", "verify_mode": "sandbox_exec_only", "passed": False, "status": "missing_symbols:solve_pde", "stderr": ""}, "C6_compliance_and_calibration", "M2_multi_capability_coordination"),
        ("hle", {"uuid": "t_c6_sign", "domain": "Math", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 12000, "truncation_count": 0, "preds": ["-9.81"], "item": {"gold": "9.81"}}, "C4_reasoning_and_quantitative_precision", "M2_multi_capability_coordination"),
        ("agent", {"uuid": "t_c6_ag", "passed": False, "malformed_tool_json": True}, "C6_compliance_and_calibration", "M1_single_axis_deficit"),
        # M3 Reasoning Drift / Overthinking
        ("code", {"uuid": "t_m3_cd", "verify_mode": "executable_assert", "passed": False, "status": "no_code", "finish_reason": "length", "avg_rtok": 65536}, "C6_compliance_and_calibration", "M3_reasoning_drift_overthinking"),
        ("hle", {"uuid": "t_m3_hl", "domain": "Physics", "is_multimodal": False, "k": 4, "pass_count": 4, "avg_rtok": 34000, "truncation_count": 0}, "C4_reasoning_and_quantitative_precision", "M3_reasoning_drift_overthinking"),
        ("agent", {"uuid": "t_m3_ag", "passed": False, "identical_tool_retry_count": 5}, "C6_compliance_and_calibration", "M3_reasoning_drift_overthinking"),
        # M0 Clean Fast Mastered Anchor
        ("code", {"uuid": "t_m0_cd", "verify_mode": "executable_assert", "passed": True, "status": "passed", "avg_rtok": 6200}, "NONE_MASTERED", "M0_mastered_clean"),
    ]


def run_selftest() -> dict[str, Any]:
    fixtures = _selftest_fixtures()
    failures: list[dict[str, Any]] = []
    verdicts: list[dict[str, Any]] = []

    for dom, rec, exp_prim, exp_mech in fixtures:
        v = classify_record(rec, domain=dom)
        verdicts.append(v)
        if v["primary_capability"] != exp_prim or v["mechanism_tag"] != exp_mech:
            failures.append({
                "id": rec["uuid"],
                "expected": (exp_prim, exp_mech),
                "got": (v["primary_capability"], v["mechanism_tag"]),
                "caps": v["capabilities"],
            })

    covered_caps = {c for v in verdicts for c in v["capabilities"]}
    if set(CAPABILITY_ORDER) - covered_caps:
        failures.append({"missing_c1_c6_coverage": sorted(set(CAPABILITY_ORDER) - covered_caps)})

    covered_mechs = {v["mechanism_tag"] for v in verdicts}
    if set(MECHANISM_ORDER) - covered_mechs:
        failures.append({"missing_m0_m4_coverage": sorted(set(MECHANISM_ORDER) - covered_mechs)})

    covered_subjs = {v["unified_subject"] for v in verdicts}
    if set(UNIFIED_SUBJECT_ORDER) - covered_subjs:
        failures.append({"missing_subject_coverage": sorted(set(UNIFIED_SUBJECT_ORDER) - covered_subjs)})

    # Reliability Audit 1: Order stability (`0.00pp` drift!)
    stab = check_order_stability([(d, r) for d, r, _, _ in fixtures])
    if not stab["passes_stability_gate"] or stab["max_bucket_drift_pp"] != 0.0:
        failures.append({"order_stability_failed": stab})

    # Reliability Audit 2: Cohen's kappa gate (`>= 0.65`)
    mock_human = [
        {"human_primary_capability": v["primary_capability"], "model_primary_capability": v["primary_capability"]}
        for v in verdicts[:15]
    ] + [
        {"human_primary_capability": "C3_formalization_and_decomposition", "model_primary_capability": "C4_reasoning_and_quantitative_precision"}
    ]
    kap = compute_cohens_kappa(mock_human, min_kappa_gate=0.65)
    if not kap["passes_kappa_gate"]:
        failures.append({"kappa_gate_failed": kap})

    # Reliability Audit 3: Defect queue extraction
    dq = extract_defect_queue(verdicts)
    if len(dq) != 3:
        failures.append({"defect_queue_count_mismatch": len(dq)})

    summary = summarize_verdicts(verdicts, label="selftest_3axis_multilabel")
    md = render_markdown_overview(summary, stability_report=stab)

    return {
        "total": len(fixtures),
        "passed": len(fixtures) - len(failures),
        "failed": len(failures),
        "covered_c1_c6_capabilities": len(covered_caps),
        "covered_m0_m4_mechanisms": len(covered_mechs),
        "covered_l1_buckets": len({v["l1_bucket"] for v in verdicts}),
        "max_order_drift_pp": stab["max_bucket_drift_pp"],
        "cohens_kappa_selftest": kap["cohens_kappa"],
        "markdown_lines": len(md.splitlines()),
        "failures": failures,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _parse_spec(spec: str) -> tuple[str, str, Path, Path | None]:
    """Parse `LABEL:DOMAIN:PATH[+ROLLOUTS_PATH]`."""
    parts = spec.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --spec {spec!r}; expected LABEL:DOMAIN:PATH[+ROLLOUTS_PATH]")
    label, dom, path_part = parts[0].strip(), parts[1].strip().lower(), parts[2].strip()
    if dom not in {"auto", "code", "vision", "hle", "agent"}:
        raise ValueError(f"Invalid domain {dom!r} in --spec; choose auto|code|vision|hle|agent")
    if "+" in path_part:
        p1, p2 = path_part.split("+", 1)
        return label, dom, Path(p1).expanduser(), Path(p2).expanduser()
    return label, dom, Path(path_part).expanduser(), None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Map multi-domain benchmark evaluations into the 2026 H2 3-Axis Multi-Label Capability Coordinate System."
    )
    ap.add_argument("--selftest", action="store_true", help="Run built-in 3-axis 4-domain self-test & reliability audits")
    ap.add_argument("--input", type=Path, default=None, help="Single evaluation JSONL input")
    ap.add_argument("--rollouts", type=Path, default=None, help="Optional rollouts JSONL to join rtok/finish_reason onto --input")
    ap.add_argument("--domain", choices=["auto", "code", "vision", "hle", "agent"], default="auto")
    ap.add_argument("--label", default="", help="Optional benchmark label for --input")
    ap.add_argument(
        "--spec",
        action="append",
        default=[],
        help="Multi-benchmark spec `LABEL:DOMAIN:PATH[+ROLLOUTS_PATH]` (repeatable)",
    )
    ap.add_argument("--top-focal-cells", type=int, default=3, help="Number of Top-ROI focal L1xSubject cells in View 3 (default: 3)")
    ap.add_argument("--check-order-stability", action="store_true", help="Permute/reverse C1..C6 order and assert max_bucket_drift_pp <= 5.0")
    ap.add_argument("--max-drift-pp", type=float, default=5.0, help="Order-stability drift gate in percentage points (default: 5.0)")
    ap.add_argument("--check-kappa", type=Path, default=None, help="JSONL with human_primary_capability/human_l1 annotations to audit Cohen's kappa")
    ap.add_argument("--min-kappa", type=float, default=0.65, help="Minimum Cohen's kappa gate (default: 0.65)")
    ap.add_argument("--extract-defect-queue", type=Path, default=None, help="Output JSONL path for M4_benchmark_defect & both_fail quarantine queue")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Optional per-item mapped verdicts JSONL")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional 3-View executive summary JSON")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional 3-View executive overview Markdown")
    args = ap.parse_args(argv)

    if args.selftest:
        res = run_selftest()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["failed"] == 0 else 1

    if args.check_kappa is not None and not args.input and not args.spec:
        ann_rows = _load_jsonl(args.check_kappa)
        k_rep = compute_cohens_kappa(ann_rows, min_kappa_gate=args.min_kappa)
        print(json.dumps(k_rep, indent=2, ensure_ascii=False))
        return 0 if k_rep["passes_kappa_gate"] else 2

    specs_to_run: list[tuple[str, str, Path, Path | None]] = []
    if args.input is not None:
        lbl = args.label or args.input.stem
        specs_to_run.append((lbl, args.domain, args.input, args.rollouts))
    for sp in args.spec:
        specs_to_run.append(_parse_spec(sp))

    if not specs_to_run:
        if args.check_order_stability:
            stab = check_order_stability([(d, r) for d, r, _, _ in _selftest_fixtures()], max_allowed_drift_pp=args.max_drift_pp)
            print(json.dumps(stab, indent=2, ensure_ascii=False))
            return 0 if stab["passes_stability_gate"] else 2
        ap.error("Provide --selftest, --check-kappa, --input <path>, or at least one --spec LABEL:DOMAIN:PATH")

    all_verdicts: list[dict[str, Any]] = []
    all_raw_with_dom: list[tuple[str, dict[str, Any]]] = []
    per_bench_summaries: list[dict[str, Any]] = []

    for lbl, dom, in_path, ro_path in specs_to_run:
        recs = _load_jsonl(in_path)
        if ro_path is not None:
            recs = merge_rollout_metadata(recs, _load_jsonl(ro_path))
        bench_verdicts = []
        for r in recs:
            all_raw_with_dom.append((dom, r))
            v = classify_record(r, domain=dom)
            v["benchmark_label"] = lbl
            bench_verdicts.append(v)
        all_verdicts.extend(bench_verdicts)
        per_bench_summaries.append(summarize_verdicts(bench_verdicts, label=lbl, top_focal_cells=args.top_focal_cells))

    overall_lbl = (
        per_bench_summaries[0]["benchmark_label"]
        if len(per_bench_summaries) == 1
        else "+".join(s["benchmark_label"] for s in per_bench_summaries)
    )
    overall = summarize_verdicts(all_verdicts, label=overall_lbl, top_focal_cells=args.top_focal_cells)

    stab_report = None
    exit_rc = 0
    if args.check_order_stability:
        stab_report = check_order_stability(all_raw_with_dom, max_allowed_drift_pp=args.max_drift_pp)
        if not stab_report["passes_stability_gate"]:
            exit_rc = 2

    kappa_report = None
    if args.check_kappa is not None:
        kappa_report = compute_cohens_kappa(_load_jsonl(args.check_kappa), min_kappa_gate=args.min_kappa)
        if not kappa_report["passes_kappa_gate"]:
            exit_rc = 2

    defect_queue = extract_defect_queue(all_verdicts)
    if args.extract_defect_queue is not None:
        args.extract_defect_queue.parent.mkdir(parents=True, exist_ok=True)
        args.extract_defect_queue.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in defect_queue) + ("\n" if defect_queue else ""),
            encoding="utf-8",
        )

    md_text = render_markdown_overview(overall, per_bench_summaries, stability_report=stab_report)

    payload: dict[str, Any] = {
        "overall": overall,
        "per_benchmark": per_bench_summaries,
        "defect_queue_count": len(defect_queue),
    }
    if stab_report is not None:
        payload["order_stability_audit"] = stab_report
    if kappa_report is not None:
        payload["cohens_kappa_audit"] = kappa_report

    if args.out_jsonl is not None:
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        args.out_jsonl.write_text(
            "\n".join(json.dumps(v, ensure_ascii=False) for v in all_verdicts) + "\n",
            encoding="utf-8",
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    return exit_rc


if __name__ == "__main__":
    sys.exit(main())
