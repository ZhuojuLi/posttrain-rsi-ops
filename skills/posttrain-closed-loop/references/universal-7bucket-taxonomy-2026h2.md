# 2026 H2 3-Axis Multi-Label Cross-Benchmark Capability Coordinate System (`C1..C6 × Subject/Modality × M1..M4`)

> **Why Upgrade Beyond Flat Single-Label Waterfalls (`arXiv:2611.13140` Order-Sensitivity Trap)**:
> Sequential single-label error taxonomies (`if bucket_1 ... elif bucket_2 ...`) force multi-factor failures into whichever category is checked first—causing **~30pp to ~50pp bucket-share swings** simply by permuting category evaluation order (`arXiv:2611.13140`, *How Should We Build Taxonomies of LLM Capabilities?*).
> [`scripts/universal_taxonomy_mapper.py`](../scripts/universal_taxonomy_mapper.py) eliminates order bias (`0.00pp` permutation drift) via an orthogonal **3-Axis Multi-Label Capability Coordinate System** while retaining deterministic `l1_bucket` (`B1..B7 + B0`) backward compatibility.

---

## 1. The 3 Orthogonal Axes

### Axis 1 — L1 Universal Atomic Capabilities (`C1..C6`, Independent Parallel Multi-Label)

Every non-mastered, non-defective item is evaluated **independently across all 6 atomic capabilities** (`primary_capability` + `secondary_capabilities: list`), tracking the full symmetric **`6 × 6` `C_i × C_j` Co-occurrence Matrix**:

| Axis 1 Capability (`C1..C6`) | Core Cognitive / Execution Scope | Cross-Domain L2 Clinical Sub-Symptoms | Automated Post-Training Prescription |
| :--- | :--- | :--- | :--- |
| **`C1_perception_and_grounding`** | Quantitative chart/diagram reading, multi-figure linking, long-prompt constraint extraction, anti-prior override, tool-output observation | `multimodal_lazy_visual_reading_underthink` (`rtok < 6K`), `vision_blind_text_shortcut_solvable` (`26%`), `vision_axis_scale_or_legend_misread`, `code_missed_prompt_helper_or_io_context`, `agent_ignored_tool_stderr_or_render_clip` | `strip_text_shortcut_and_enforce_visual_or_prompt_evidence_inventory_sft` |
| **`C2_domain_knowledge`** | PhD concepts, theorems, literature facts, specialized symbols, library/tool conventions | `fast_0ofk_phd_domain_concept_unknown` (`rtok < 5K`), `domain_mechanism_or_terminology_rubric_gap`, `scientific_library_api_convention_gap`, `unrecognized_domain_or_diagram_symbol`, `mcq_at_random_chance_domain_blindspot` | `grounded_domain_corpus_or_neutral_spec_coldstart_sft` |
| **`C3_formalization_and_decomposition`** | Problem -> mathematical model, governing equations, algorithmic skeleton, subproblem decomposition, fault localization | `multistep_governing_equation_or_model_formulation_break`, `unconverged_problem_formulation_truncation`, `visual_spatial_or_multicurve_model_formulation_error`, `code_algorithmic_complexity_decomposition_timeout`, `agent_fault_localization_or_plan_decomposition_error` | `arm_a_v2_modeling_skeleton_sft_and_subproblem_decomposition` |
| **`C4_reasoning_and_quantitative_precision`** | Multi-hop symbolic/numeric derivation, dimensional/unit/sign conservation, global quantitative consistency | `multihop_symbolic_or_quantitative_derivation_slip`, `pass_k_stochastic_multihop_derivation_variance`, `open_short_answer_sign_flip_drift` / `unit_or_factor_drift`, `multihop_algebraic_or_unit_rumination_loop` | `multihop_derivation_sft_invariant_checklist_and_zpd_rlvr` |
| **`C5_executable_implementation`** | Bug-free code translation, scientific library APIs/kwargs, numerical stability, array broadcasting & edge handling | `code_library_api_or_kwarg_hallucination` (e.g. unsupported `expm(..., check_finite=...)`), `code_array_broadcast_shape_or_runtime_exception` (`(40,9)` vs `(40,51)`), `code_executable_algorithm_implementation_bug` | `sandbox_verified_api_and_broadcast_robust_code_sft_rlvr` |
| **`C6_compliance_and_calibration`** | Strict output format / signature / `\boxed{}` / tool-JSON schema compliance, token-budget calibration, principled abstention | `max_token_budget_exhaustion_without_boxed_conclusion`, `code_missing_symbol_or_signature_contract_mismatch`, `clean_stop_missing_boxed_or_final_delimiter`, `agent_malformed_tool_json_or_schema_violation`, `agent_uncalibrated_tool_retry_or_budget_exhaustion` | `strict_schema_signature_contract_rlvr_and_stop_dpo_calibration` |

### Axis 2 — Static `Unified Subject × Modality Form` Metadata *(Zero Attribution Cost, Never Mixed into Axis 1)*
- **`unified_subject` (5 Canonical Domains)**: `Math` | `Physics_Materials` | `Chemistry_Biology` | `CS_Engineering` | `Humanities_Social_Business_Arts`
- **`modality_form` (4 Canonical Modalities)**: `text_only` | `single_image` | `multi_image_chart_formula` | `code_execution`

### Axis 3 — Orthogonal Failure Mechanism Tag (`M1..M4`, plus `M0` & `competence_band`)
- **`M1_single_axis_deficit`**: Single L1 capability failed -> targeted single-skill SFT or ZPD RLVR.
- **`M2_multi_capability_coordination`**: `>= 2` L1 capabilities co-failed (e.g., `C1+C4` chart reading + derivation, `C3+C5` modeling + array broadcast) -> composite multi-hop `Arm A v2` chain synthesis.
- **`M3_reasoning_drift_overthinking`**: Approached right path or `finish_reason == "length"` truncation / retry loop / bloated `k/k` CoT (`> 25K` `rtok`) -> shortest-clean CoT compression + zero-cost **`Stop-DPO`**.
- **`M4_benchmark_defect`**: Broken label/fixture, unverified/dirty Gold, over-tight tolerance, or student+teacher `both_fail` -> **physically isolate into defect queue; NEVER feed into SFT/RLVR synthesis!**
- *(Orthogonal `competence_band`: `0_of_k` | `1_to_k_minus_1` | `k_of_k`, plus `M0_mastered_clean` fast `k/k` anchors capped at `<= 10–16%` via D² coreset sampling.)*

---

## 2. Built-In 4 Cheap Reliability Audits & 3-View Checkpoint Output

1. **`6 × 6` Multi-Label Co-occurrence Matrix (`C_i × C_j`)**: Surfaces compound bottlenecks (`C3 × C4`, `C4 × C6`, `C1 × C4`, `C3 × C5`) hidden by single-label schemas.
2. **Order-Permutation Stability Gate (`--check-order-stability`)**: Reverses and randomly permutes `C1..C6` evaluation order across 14 permutations, asserting `max_bucket_drift_pp <= 5.0` (`0.00pp` achieved!).
3. **Human-vs-Mapper Agreement Gate (`--check-kappa <annotations.jsonl>`)**: Computes Cohen's $\kappa$ and multi-label Jaccard overlap, enforcing $\kappa \ge 0.65$.
4. **Automated Defect Quarantine (`--extract-defect-queue <out.jsonl>`)**: Auto-extracts `M4_benchmark_defect`, unverified `0/k` Golds, and student+teacher `both_fail` items before synthesis.

Every `--out-md` / `--out-json` report emits **3 Standard Checkpoint Views**:
- **View 1**: L1 Cross-Benchmark Capability Profile (`C1..C6`), Axis 3 Mechanism Profile (`M1..M4`), & `6 × 6` Co-occurrence Matrix.
- **View 2**: `L1 × Unified Subject` Cross-Benchmark Resonance & Gap Heatmap (excluding `M4` & `M0`), spotlighting cells shared across Code + Vision + Frontier STEM.
- **View 3**: `CRAFT` / `ImproveAnyTask` **Focal-Problem Selection** — auto-selects the Top 3 highest-ROI `(L1 × Subject)` cells (capped at `<= 2` per L1 capability for structural coverage) and drills down *only* those focal cells into 3–5 L2 sub-clusters and actionable synthesis recipes.

---

## 3. Live Empirical Validation (`581` Items: `HLE-561` Text+Vision + `SciCode-20` 65K Execution)

- **Order-Stability Verification**: **`max_bucket_drift_pp = 0.00pp`** across 14 permutations (`PASS`), eliminating the **`29.9pp`** bucket swing exhibited by a sequential single-label waterfall on the exact same `581` items!
- **Axis 3 Partition (`581` items)**: `M1_single_axis_deficit = 181 (31.1%)`, `M2_multi_capability_coordination = 118 (20.3%)`, `M3_reasoning_drift_overthinking = 110 (18.9%)`, `M4_benchmark_defect = 26 (4.5%, quarantined)`, `M0_mastered_clean = 146 (25.1%, D² capped)`.
- **Axis 2 Modality Coverage**: `text_only = 450`, `single_image = 11`, `multi_image_chart_formula = 100`, `code_execution = 20`.

| Axis 1 Capability (`C1..C6`) | Combined Multi-Label (`581`) | Primary (`409` Act.) | `HLE-561` (`49K`) | `SciCode-20` (`65K`) | Top Co-Occurring Partner (`C_i × C_j`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`C1_perception_and_grounding`** | `68` (`11.7%`) | `38` | `68` (`12.1%`) | `0` (`0.0%`) | `C1 × C4 = 44`, `C1 × C3 = 14` (chart reading + derivation) |
| **`C2_domain_knowledge`** | `41` (`7.1%`) | `38` | `40` (`7.1%`) | `1` (`5.0%`) | `C2 × C4 = 2`, `C2 × C5 = 1` (`scipy` API kwarg convention) |
| **`C3_formalization_and_decomposition`** | `148` (`25.5%`) | `51` | `141` (`25.1%`) | `7` (`35.0%`) | `C3 × C4 = 142`, `C3 × C6 = 64`, `C3 × C5 = 7` |
| **`C4_reasoning_and_quantitative_precision`** | `340` (`58.5%`) | `215` | `331` (`59.0%`) | `9` (`45.0%`) | `C3 × C4 = 142`, `C4 × C6 = 88`, `C1 × C4 = 44` |
| **`C5_executable_implementation`** | `8` (`1.4%`) | `3` | `0` (`0.0%`) | `8` (`40.0%`) | `C3 × C5 = 7`, `C5 × C6 = 5` (algorithm + broadcast/truncation) |
| **`C6_compliance_and_calibration`** | `93` (`16.0%`) | `64` | `80` (`14.3%`) | `13` (`65.0%`) | `C4 × C6 = 88`, `C3 × C6 = 64` (budget non-termination / box drift) |

- **View 3 Auto-Selected Top-3 Focal Cells**:
  1. **`C4 × Chemistry_Biology` (`n=129`, `ROI=138.5`)** -> Multi-hop quantitative/symbolic derivation SFT + invariant checklist + 50/50 ZPD RLVR.
  2. **`C4 × Physics_Materials` (`n=103`, `ROI=132.1`)** -> Composite `Arm A v2` 4-layer clean-room SFT + 50/50 ZPD RLVR + `Stop-DPO`.
  3. **`C3 × Physics_Materials` (`n=55`, `0/4` dead-zone, `ROI=75.9`)** -> Governing-equation formalization & decomposition `Arm A v2` SFT (`45.5%` unconverged truncation + `41.8%` multi-step formulation break).

---

## 4. Standard CLI Usage

```bash
# 1) Built-in 4-domain 3-axis self-test (verifies C1..C6, M0..M4, 0.00pp order stability, and kappa >= 0.65)
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py --selftest

# 2) Multi-benchmark 3-View report + Order-Stability Audit + M4 Defect Quarantine Queue
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py \
  --spec "HLE-Sweep:hle:$WORK/candidate_item_agg.jsonl" \
  --spec "Code-Eval:code:$WORK/graded_details.jsonl+$WORK/rollouts.jsonl" \
  --check-order-stability \
  --extract-defect-queue "$WORK/taxonomy/m4_defect_quarantine.jsonl" \
  --out-jsonl "$WORK/taxonomy/mapped_3axis.jsonl" \
  --out-json "$WORK/taxonomy/overview_3view.json" \
  --out-md "$WORK/taxonomy/overview_3view.md"

# 3) Human-vs-Mapper Cohen's kappa agreement audit (gate >= 0.65)
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py --check-kappa "$WORK/taxonomy/human_spotcheck_30.jsonl" --min-kappa 0.65
```
