"""
Antigravity `run_workflow` script for multi-track B01/B10 diagnosis, failure-skeleton
synthesis planning, and cross-family blind QA using `sft-gap-distill-loop`.

Invoke via `run_workflow(ScriptPath=..., Description=..., Args={...})`:
  Args:
    - diag_summary_path: path to aggregated B01/B10 JSON summary (Drive-75% ONLY!)
    - tracks: list of track names to fan out across (e.g. ["knowledge", "multimodal", "scicode"])
    - target_samples: total target SFT samples (e.g. 2500)
    - audit_sample_path: optional path to post-synthesis audit_passed.jsonl for cross-family spot review
"""

diag_summary_path = args["diag_summary_path"]
tracks = args.get("tracks", ["track_1", "track_2", "track_3"])
target_samples = int(args.get("target_samples", 2500))
audit_sample_path = args.get("audit_sample_path", "")

phase("1. Fan-out per-track B01/B10 failure-skeleton extraction")
log(f"Analyzing {len(tracks)} tracks from {diag_summary_path} (target={target_samples})")

skeleton_schema = {
    "type": "object",
    "properties": {
        "track": {"type": "string"},
        "dominant_failure_mode": {"type": "string"},
        "truncation_share": {"type": "number"},
        "top_failure_skeletons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "stratum": {"type": "string"},
                    "skeleton": {"type": "string"},
                    "recommended_carrier": {"type": "string"},
                    "weight_pct": {"type": "number"},
                },
                "required": ["stratum", "skeleton", "recommended_carrier", "weight_pct"],
            },
        },
        "b10_protection_notes": {"type": "string"},
    },
    "required": ["track", "dominant_failure_mode", "truncation_share", "top_failure_skeletons", "b10_protection_notes"],
}

track_reports = await parallel(
    tracks,
    lambda t: agent(
        f"Read ONLY aggregated Drive-75% metrics in {diag_summary_path} for track '{t}'. "
        "NEVER read local_holdout_25/. Extract abstract, transferable B01 failure skeletons "
        "(distinguishing overthinking truncation vs true capability gaps), propose fresh external/programmatic "
        "carriers (never raw benchmark questions or shallow rewrites), and note B10 strengths to protect.",
        schema=skeleton_schema,
        role=f"Skeleton Analyst ({t})",
        type_name="research",
    ),
)

phase("2. Aggregate unified synthesis recipe proposal")
recipe_schema = {
    "type": "object",
    "properties": {
        "total_target_samples": {"type": "integer"},
        "global_selection_strategy": {"type": "string"},
        "track_budgets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "track": {"type": "string"},
                    "samples": {"type": "integer"},
                    "self_replay_samples": {"type": "integer"},
                    "key_skeletons": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["track", "samples", "self_replay_samples", "key_skeletons"],
            },
        },
        "risks_and_human_decisions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["total_target_samples", "global_selection_strategy", "track_budgets", "risks_and_human_decisions"],
}

unified_recipe = await agent(
    f"Combine these per-track B01/B10 analyses into a single {target_samples}-sample SFT synthesis recipe: "
    f"{track_reports}. Balance ROI across tracks, allocate 8-10% self-replay for B10 protection, "
    "and list key decisions for human approval before Stage 4 synthesis.",
    schema=recipe_schema,
    role="Recipe Synthesizer",
    type_name="research",
)

qa_summary = None
if audit_sample_path:
    phase("3. Optional blind spot-QA on exported SFT pack")
    qa_schema = {
        "type": "object",
        "properties": {
            "checked": {"type": "integer"},
            "brand_or_canary_leaks": {"type": "integer"},
            "reasoning_defects": {"type": "integer"},
            "verdict": {"type": "string"},
            "notes": {"type": "string"},
        },
        "required": ["checked", "brand_or_canary_leaks", "reasoning_defects", "verdict", "notes"],
    }
    qa_summary = await agent(
        f"Spot-check 15 stratified samples from {audit_sample_path} for reasoning coherence, "
        "looping, third-person teacher brand leaks, tool/reference leakage, and format compliance.",
        schema=qa_schema,
        role="Blind SFT Auditor",
        type_name="research",
    )

log("Workflow complete — awaiting human approval of unified_recipe before Stage 4.")
{"track_reports": track_reports, "unified_recipe": unified_recipe, "qa_summary": qa_summary}
