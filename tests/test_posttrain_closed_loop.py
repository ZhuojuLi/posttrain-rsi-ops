"""Offline unit tests for posttrain-closed-loop (0 external API calls, 0 secrets)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "skills" / "posttrain-closed-loop" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import decontaminate_v2 as decontam  # noqa: E402
import partition_and_d2_curate as router  # noqa: E402
import ppl_anomaly_prescreen as ppl_pre  # noqa: E402
import render_widescreen_report as wrep  # noqa: E402
import scaffold_hygiene_and_stop_dpo as sh_dpo  # noqa: E402
import swift_prep_and_audit as sprep  # noqa: E402
import typed_verifier as tver  # noqa: E402
import universal_taxonomy_mapper as utax  # noqa: E402


class TestDecontaminateV2(unittest.TestCase):
    def setUp(self) -> None:
        self.stems = [
            (
                "EvalBench-Matrix",
                "q_mat_1",
                (
                    "Compute the eigenvalues of the binary adjacency grid:\n"
                    "[[0, 1, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 1], [1, 0, 0, 0, 0], [1, 1, 0, 0, 1]]\n"
                    "under periodic boundary conditions for the crystal Hamiltonian."
                ),
            ),
            (
                "EvalBench-Code",
                "q_imp_1",
                (
                    "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
                    "Calculate the anomalous Hall conductivity tensor for a kagome Weyl semimetal lattice "
                    "using Kubo-Greenwood linear response integration over the hexagonal Brillouin zone."
                ),
            ),
            (
                "EvalBench-Vision",
                "q_vis_1",
                (
                    "Examine the transmission electron micrograph showing mitochondrial cristae remodeling "
                    "following acute oligomycin ATP synthase inhibition in cardiomyocytes and determine "
                    "the fractional matrix volume expansion ratio."
                ),
            ),
        ]
        self.index = decontam.DecontamIndexV2(self.stems)

    def test_matrix_and_digit_13gram_zero_false_positives(self) -> None:
        clean_matrix_problem = (
            "## Problem Description\n"
            "Identify connected active clusters in a 2D crystal plane represented by:\n"
            "crystal_grid = np.array([[0, 1, 1, 0, 0], [0, 1, 0, 1, 0], [0, 0, 0, 1, 1], "
            "[1, 0, 0, 0, 0], [1, 1, 0, 0, 1]])\n"
            "Return geometric centroids for each connected component."
        )
        bad, reason, bench, _ = self.index.check(clean_matrix_problem)
        self.assertFalse(bad, f"Expected 0 FP on binary matrix 13-gram, got {reason} ({bench})")

        indexed_math = "Let x_0 + x_1 + x_2 + x_3 + x_4 + x_5 + x_6 + x_7 + x_8 = 0 1 2 3 4 5 in our solver."
        bad2, reason2, _, _ = self.index.check(indexed_math)
        self.assertFalse(bad2, f"Expected 0 FP on low-entropy indexed math, got {reason2}")

    def test_python_import_header_zero_false_positives(self) -> None:
        clean_code_problem = (
            "Implement a stochastic trajectory simulator in Python:\n"
            "```python\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "```\n"
            "Generate Gaussian clusters and compute coordinate variance."
        )
        bad, reason, bench, _ = self.index.check(clean_code_problem)
        self.assertFalse(bad, f"Expected 0 FP on standard Python import boilerplate, got {reason} ({bench})")

    def test_genuine_prose_13gram_and_8gram_caught(self) -> None:
        leaked_13gram = (
            "Write a solver to calculate the anomalous Hall conductivity tensor for a kagome Weyl "
            "semimetal lattice using Kubo-Greenwood linear response."
        )
        bad, reason, bench, qid = self.index.check(leaked_13gram)
        self.assertTrue(bad)
        self.assertEqual(reason, "ngram_13")
        self.assertEqual((bench, qid), ("EvalBench-Code", "q_imp_1"))

        paraphrased = (
            "Examine the transmission electron micrograph showing mitochondrial cristae remodeling "
            "following acute oligomycin adenosine synthase inhibition in cardiomyocytes and determine "
            "the fractional matrix volume expansion ratio."
        )
        bad_p, reason_p, bench_p, _ = self.index.check(paraphrased)
        self.assertTrue(bad_p)
        self.assertTrue(reason_p.startswith("ngram_8_contain_"), f"Expected 8-gram containment hit, got {reason_p}")
        self.assertEqual(bench_p, "EvalBench-Vision")

    def test_multimodal_list_content_extraction_and_cli(self) -> None:
        leaked_mm_row = {
            "uuid": "mm-leak-001",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}},
                        {
                            "type": "text",
                            "text": (
                                "Please examine the transmission electron micrograph showing mitochondrial cristae "
                                "remodeling following acute oligomycin ATP synthase inhibition in cardiomyocytes."
                            ),
                        },
                    ],
                }
            ],
        }
        clean_mm_row = {
            "uuid": "mm-clean-002",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}},
                        {"type": "text", "text": "Read the phase diagram pressure at 450 K from the plotted curve."},
                    ],
                }
            ],
        }
        extracted = decontam.extract_text(leaked_mm_row, ["messages"])
        self.assertIn("mitochondrial cristae remodeling", extracted)
        self.assertNotIn("iVBORw0KGgo", extracted)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bench_f = td_path / "eval_bench.jsonl"
            cand_f = td_path / "cand.jsonl"
            clean_f = td_path / "clean.jsonl"
            rep_f = td_path / "report.json"

            with bench_f.open("w", encoding="utf-8") as f:
                for _, qid, txt in self.stems:
                    f.write(json.dumps({"id": qid, "prompt": txt}) + "\n")
            with cand_f.open("w", encoding="utf-8") as f:
                f.write(json.dumps(leaked_mm_row) + "\n")
                f.write(json.dumps(clean_mm_row) + "\n")

            rc = decontam.main([
                "--candidate", str(cand_f),
                "--bench-spec", f"EvalBench={bench_f}:prompt:id",
                "--clean-out", str(clean_f),
                "--report", str(rep_f),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(rep_f.read_text(encoding="utf-8"))
            self.assertEqual(rep["scanned"], 2)
            self.assertEqual(rep["contaminated"], 1)
            self.assertEqual(rep["clean_kept"], 1)
            kept_rows = [json.loads(x) for x in clean_f.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(kept_rows), 1)
            self.assertEqual(kept_rows[0]["uuid"], "mm-clean-002")


class TestTypedVerifier(unittest.TestCase):
    def test_selftest_100_percent(self) -> None:
        st = tver.run_selftest()
        self.assertEqual(st["failed"], 0, f"Selftest failures: {st['failures']}")
        self.assertGreaterEqual(st["passed"], 45)

    def test_negative_control_under_1_percent(self) -> None:
        nc = tver.run_negative_control(tver._builtin_neg_control_corpus())
        self.assertEqual(
            nc["positive_self_check"]["passed"],
            nc["positive_self_check"]["checked"],
        )
        self.assertLess(nc["negative_control"]["false_accept_rate"], 0.01)
        self.assertEqual(nc["negative_control"]["total_false_accepts"], 0)

    def test_cli_selftest_and_neg_control(self) -> None:
        rc = tver.main(["--selftest", "--neg-control"])
        self.assertEqual(rc, 0)


class TestPartitionAndD2Curate(unittest.TestCase):
    def test_flock_and_partial_tail_truncation_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "stream.jsonl"
            valid_rec = {"uuid": "u-001", "val": 1}
            out_p.write_bytes((json.dumps(valid_rec) + "\n" + '{"uuid": "u-002", "broken": ').encode("utf-8"))

            with router.CrashSafeAppendWriter(out_p) as w1:
                self.assertGreater(w1.truncated_partial_bytes, 0)
                self.assertIn("u-001", w1.completed_uuids)
                self.assertNotIn("u-002", w1.completed_uuids)
                with self.assertRaises(RuntimeError):
                    with router.CrashSafeAppendWriter(out_p):
                        pass
                w1.write_record({"uuid": "u-002", "val": 2})

            rows = [json.loads(ln) for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual([r["uuid"] for r in rows], ["u-001", "u-002"])

    def test_k16_binomial_mcq_chance_filter(self) -> None:
        mcq_item = {"question_type": "mcq", "options": ["A", "B", "C", "D"], "gold": "B"}
        b_chance = router.classify_competence_band(mcq_item, 16, 4, alpha=0.10)
        self.assertEqual(b_chance["band"], "diagnose_mcq_chance")
        self.assertFalse(b_chance["above_chance"])

        b_five = router.classify_competence_band(mcq_item, 16, 5, alpha=0.10)
        self.assertEqual(b_five["band"], "diagnose_mcq_chance")

        b_real = router.classify_competence_band(mcq_item, 16, 8, alpha=0.10)
        self.assertEqual(b_real["band"], "boundary_zpd")
        self.assertTrue(b_real["above_chance"])

    def test_competence_partition_zero_overlap_and_consistency_gates(self) -> None:
        records = [
            {
                "id": "dev_001",
                "domain": "physics",
                "prompt": "Frozen proxy dev question on Landau levels.",
                "gold": "42",
                "n_trials": 4,
                "n_pass": 2,
            },
            {
                "id": "blind_001",
                "domain": "biomed",
                "prompt": "Calculate allosteric Hill coefficient for mutant hemoglobin tetramer.",
                "gold": "2.8",
                "n_trials": 4,
                "n_pass": 0,
            },
            {
                "id": "mcq_lucky_001",
                "domain": "chem",
                "question_type": "mcq",
                "options": ["A", "B", "C", "D"],
                "prompt": "Which orbital hybridizes?\nA. sp\nB. sp2\nC. sp3\nD. dsp2",
                "gold": "C",
                "n_trials": 16,
                "n_pass": 4,
            },
            {
                "id": "leak_001",
                "domain": "physics",
                "prompt": "Find the ground state energy in eV.",
                "gold": "13.6",
                "rollouts": [
                    {
                        "reasoning": "According to the hint and reference solution, we must not mention the draft; energy is 13.6 eV." * 2,
                        "content": "Final Answer: \\boxed{13.6}",
                    },
                    {"reasoning": "Wrong attempt.", "content": "\\boxed{0}"},
                ],
            },
            {
                "id": "incons_001",
                "domain": "cs",
                "question_type": "mcq",
                "options": ["A", "B", "C", "D"],
                "prompt": "Complexity class?\nA. P\nB. NP\nC. PSPACE\nD. EXP",
                "gold": "B",
                "n_trials": 16,
                "n_pass": 8,
                "correct_traces": [
                    {
                        "reasoning": "Analyzing reductions carefully across polynomial verifiers... Therefore, the correct option is A.",
                        "content": "Final Answer: \\boxed{B}",
                    }
                ],
            },
        ]
        for idx in range(24):
            val = 100 + idx
            records.append({
                "id": f"bound_{idx:03d}",
                "domain": "physics" if idx % 2 == 0 else "chem",
                "prompt": f"Compute invariant quantity #{idx} for coupled harmonic system {idx}.",
                "gold": str(val),
                "rollouts": [
                    {
                        "reasoning": (
                            f"Step 1: Set up the Lagrangian for coupled system {idx}. "
                            f"Step 2: Solve secular determinant to obtain exact eigenvalue {val}."
                        ),
                        "content": f"Final Answer: \\boxed{{{val}}}",
                    },
                    {
                        "reasoning": "Alternative failed sign check yielding 0.",
                        "content": "Final Answer: \\boxed{0}",
                    },
                ],
            })
        for idx in range(10):
            val = 500 + idx
            records.append({
                "id": f"easy_{idx:03d}",
                "domain": "math",
                "prompt": f"Evaluate elementary integral #{idx} over unit interval.",
                "gold": str(val),
                "rollouts": [
                    {
                        "reasoning": f"Direct antiderivative evaluation for problem {idx} cleanly gives {val} every time." * 2,
                        "content": f"Final Answer: \\boxed{{{val}}}",
                    }
                    for _ in range(4)
                ],
            })

        res = router.partition_candidates(
            records,
            exclude_ids={"dev_001"},
            sft_share=0.50,
            anchor_max_ratio=0.10,
        )
        summary = res["summary"]
        self.assertEqual(summary["zero_overlap_checks"]["sft_rlvr_uuid_overlap"], 0)
        self.assertEqual(summary["zero_overlap_checks"]["sft_rlvr_prompt_overlap"], 0)
        self.assertEqual(summary["zero_overlap_checks"]["holdout_id_overlap"], 0)
        self.assertEqual(summary["blindspot_0_of_k_rescue_queue"], 1)
        self.assertEqual(summary["mcq_chance_quarantined"], 1)
        self.assertGreater(summary["sft_boundary_main"], 5)
        self.assertGreater(summary["rlvr_total"], 5)
        self.assertLessEqual(summary["sft_easy_d2_anchors"], int(0.10 * summary["sft_boundary_main"]))

        sft_ids = {r["id"] for r in res["sft"]}
        self.assertNotIn("leak_001", sft_ids)
        self.assertNotIn("incons_001", sft_ids)
        self.assertNotIn("dev_001", sft_ids)

    def test_d2_diversity_tv_calculation_and_replay_digest(self) -> None:
        keep = [{"domain": "A"}] * 50 + [{"domain": "B"}] * 50
        sel = [{"domain": "A"}] * 52 + [{"domain": "B"}] * 48
        tv = router.compute_tv_distance(keep, sel, ["domain"])
        self.assertAlmostEqual(tv["domain"], 0.02, places=6)

        pool = []
        domains = ["biomed", "physics", "chemistry", "cs", "humanities"]
        diffs = ["medium", "hard"]
        for i in range(200):
            pool.append({
                "id": f"item_{i:04d}",
                "domain": domains[i % len(domains)],
                "difficulty": diffs[(i // len(domains)) % len(diffs)],
                "prompt": f"Unique scientific problem #{i} on topic {domains[i % 5]} phenomenon {i * 17 % 97}.",
            })

        selected, manifest = router.stratified_d2_sample(
            pool,
            40,
            seed=42,
            stratify_by=["domain"],
            tv_attrs=["domain", "difficulty"],
        )
        self.assertEqual(len(selected), 40)
        self.assertLess(manifest["tv_distance_keep_vs_selected"]["domain"], 0.043)
        self.assertLess(manifest["tv_distance_keep_vs_selected"]["difficulty"], 0.05)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_f = td_p / "pool.jsonl"
            out_d = td_p / "d2_out"
            with in_f.open("w", encoding="utf-8") as f:
                for r in pool:
                    f.write(json.dumps(r) + "\n")
            rc1 = router.main([
                "d2-sample",
                "--input", str(in_f),
                "--out-dir", str(out_d),
                "--sample-count", "40",
                "--stratify-by", "domain",
                "--tv-attrs", "domain,difficulty",
                "--max-tv", "0.05",
            ])
            self.assertEqual(rc1, 0)
            rc2 = router.main([
                "verify-replay",
                "--input", str(in_f),
                "--manifest", str(out_d / "replay_manifest.json"),
            ])
            self.assertEqual(rc2, 0)


class TestSwiftPrepAndAudit(unittest.TestCase):
    def test_preserves_long_thinking_and_fixes_all_3_landmines(self) -> None:
        long_thought = " ".join(
            f"Step {i}: Integrate radial Schrodinger equation with decomposed tilde E\u0303_{i}."
            for i in range(1800)
        )
        raw_rec = {
            "uuid": "long-think-001",
            "messages": [
                {"role": "user", "content": "Compute the bound-state resonance energy."},
                {
                    "role": "assistant",
                    "reasoning_content": long_thought,
                    "content": "Final Answer: \\boxed{-13.6\\text{ eV}}",
                },
            ],
        }
        ready, diag = sprep.prepare_single_record(
            raw_rec,
            max_thinking_tokens=65536,
            reasoning_effort="xhigh",
        )
        self.assertIsNotNone(ready)
        assert ready is not None
        self.assertEqual(ready["uuid"], "long-think-001")
        self.assertEqual(ready["tools"], "[]")
        self.assertEqual(ready["chat_template_kwargs"], {"reasoning_effort": "xhigh"})
        self.assertTrue(diag["nfc_changed"])
        self.assertGreater(diag["thinking_tokens"], 5000)

        think_msg = ready["messages"][2]
        ans_msg = ready["messages"][3]
        self.assertTrue(think_msg["content"].startswith("<think>\nStep 0:"))
        self.assertIn("\u1ebc_0", think_msg["content"])
        self.assertTrue(think_msg["loss"])
        self.assertGreater(think_msg["loss_scale"], 0.0)
        self.assertIn("\\boxed{-13.6", ans_msg["content"])

        rep = sprep.audit_train_val_splits([ready])
        self.assertEqual(rep["status"], "PASS")

    def test_rejects_unsafe_2048_ceiling_and_blocks_silent_overlong_wipe(self) -> None:
        rec = {
            "uuid": "u-test",
            "messages": [
                {"role": "user", "content": "Solve ODE."},
                {"role": "assistant", "reasoning_content": "word " * 6000, "content": "y = exp(x)"},
            ],
        }
        with self.assertRaises(ValueError):
            sprep.prepare_single_record(rec, max_thinking_tokens=2048)

        with self.assertRaises(sprep.SFTPrepValidationError):
            sprep.prepare_single_record(rec, max_thinking_tokens=5000, overlong_policy="error")

        dropped_row, diag = sprep.prepare_single_record(rec, max_thinking_tokens=5000, overlong_policy="drop")
        self.assertIsNone(dropped_row)
        self.assertIn("overlong_thinking", diag["dropped_reason"])

    def test_blocks_bare_short_answer_ppl_downweighting(self) -> None:
        short_boxed_rec = {
            "uuid": "ppl-trap-001",
            "ppl": 679.32,
            "messages": [
                {"role": "user", "content": "Find minimum Biot integer N."},
                {"role": "assistant", "reasoning_content": "Detailed heat transfer derivation..." * 10, "content": "\\boxed{7}"},
            ],
        }
        with self.assertRaises(sprep.SFTPrepValidationError):
            sprep.prepare_single_record(
                short_boxed_rec,
                reduce_high_ppl_weight=True,
                max_ppl=2.0,
            )

    def test_train_val_sha256_overlap_caught(self) -> None:
        r1, _ = sprep.prepare_single_record({
            "uuid": "tr-1",
            "messages": [
                {"role": "user", "content": "Derive the dispersion relation for surface plasmons."},
                {"role": "assistant", "reasoning_content": "Maxwell boundary conditions..." * 5, "content": "w = w_p / sqrt(2)"},
            ],
        })
        r2_leak, _ = sprep.prepare_single_record({
            "uuid": "va-1",
            "messages": [
                {"role": "user", "content": "Derive the dispersion relation for surface plasmons."},
                {"role": "assistant", "reasoning_content": "Different reasoning chain..." * 5, "content": "omega = omega_p / sqrt(2)"},
            ],
        })
        assert r1 is not None and r2_leak is not None
        with self.assertRaises(sprep.SFTPrepValidationError):
            sprep.audit_train_val_splits([r1], [r2_leak])


class TestVerifierTemplateTracebackTailFix(unittest.TestCase):
    def test_stderr_preserves_assertion_tail_beyond_800_chars(self) -> None:
        vt_path = REPO_ROOT / "skills" / "exec-assert-code-synth" / "scripts" / "verifier_template.py"
        self.assertTrue(vt_path.is_file(), f"Missing {vt_path}")
        spec = importlib.util.spec_from_file_location("verifier_template", vt_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        long_suite = (
            "def _deep_frame(depth):\n"
            "    if depth > 0:\n"
            "        return _deep_frame(depth - 1)\n"
            "    assert add_one(1) == 999, 'TAIL_SENTINEL_ASSERT_98765'\n"
            "_deep_frame(25)\n"
        )
        res = mod.verify_one(
            "```python\ndef add_one(x):\n    return x + 1\n```",
            {"uuid": "tb-tail-1", "id": "tb-1", "verify_mode": "executable_assert", "test_suite": long_suite},
        )
        self.assertFalse(res["passed"])
        self.assertIn("TAIL_SENTINEL_ASSERT_98765", res["stderr"])


class _MockFastOffsetTokenizer:
    """Deterministic whitespace/char-span fast tokenizer mock with exact `offset_mapping`."""

    is_fast = True
    chat_template = "mock_thinking_v1"

    def apply_chat_template(
        self,
        history: list[dict],
        tools: list | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
    ) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n" for m in history]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n" + ("<think>" if enable_thinking else ""))
        return "".join(parts)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_attention_mask: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict:
        import re as _re

        input_ids = []
        offsets = []
        for idx, m in enumerate(_re.finditer(r"\S+", text)):
            tok_str = m.group(0)
            tok_id = (sum(ord(c) for c in tok_str) + len(tok_str) * 31 + idx) % 50000 + 10
            input_ids.append(tok_id)
            offsets.append((m.start(), m.end()))
        return {"input_ids": input_ids, "offset_mapping": offsets}


class TestPPLAnomalyPrescreen(unittest.TestCase):
    def test_score_offset_alignment_include_thinking_and_checkpoint_resume(self) -> None:
        import asyncio

        tok = _MockFastOffsetTokenizer()
        row = {
            "uuid": "ppl-sc-001",
            "messages": [
                {"role": "user", "content": "Compute Biot integer N."},
                {
                    "role": "assistant",
                    "reasoning_content": "Apply lumped capacitance heat balance yielding N = 7.",
                    "content": "Final Answer: \\boxed{7}",
                },
            ],
        }
        raw_bytes = (json.dumps(row) + "\n").encode("utf-8")

        rec_t, ids_t, pos_t = ppl_pre.prepare_row_for_logprobs(
            tok, 1, len(raw_bytes), raw_bytes, include_thinking=True, score_span="answer"
        )
        self.assertTrue(rec_t["include_thinking"])
        self.assertIsNotNone(ids_t)
        assert ids_t is not None
        self.assertEqual(len(pos_t), 3)
        self.assertGreater(len(ids_t), len(pos_t) + 8)

        rec_cold, ids_cold, pos_cold = ppl_pre.prepare_row_for_logprobs(
            tok, 1, len(raw_bytes), raw_bytes, include_thinking=False, score_span="answer"
        )
        self.assertFalse(rec_cold["include_thinking"])
        assert ids_cold is not None
        self.assertEqual(len(pos_cold), 3)
        self.assertLess(len(ids_cold), len(ids_t))

        calls = 0

        def fake_http_post(payload: dict) -> dict:
            nonlocal calls
            calls += 1
            choices = []
            for b_idx, id_seq in enumerate(payload["prompt"]):
                lp = [{str(tid): {"logprob": -0.5}} if p > 0 else None for p, tid in enumerate(id_seq)]
                choices.append({"index": b_idx, "prompt_logprobs": lp})
            return {"choices": choices}

        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in.jsonl"
            out_p = Path(td) / "scores.jsonl"
            row2 = {
                "uuid": "ppl-sc-002",
                "messages": [
                    {"role": "user", "content": "Call weather tool."},
                    {
                        "role": "assistant",
                        "reasoning_content": "Need temperature in Tokyo.",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}}],
                    },
                ],
            }
            in_p.write_text(json.dumps(row) + "\n" + json.dumps(row2) + "\n", encoding="utf-8")

            rep1 = asyncio.run(
                ppl_pre.run_score_pipeline(
                    in_p,
                    out_p,
                    tokenizer=tok,
                    tokenizer_sha256="tok_sha_mock",
                    template_sha256="tpl_sha_mock",
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="DUMMY",
                    model="mock-model",
                    include_thinking=True,
                    batch_size=1,
                    http_post_fn=fake_http_post,
                )
            )
            self.assertEqual(rep1["rows"], 2)
            self.assertEqual(calls, 2)

            with out_p.open("ab") as f:
                f.write(b'{"line": 99, "corrupted_tail": ')
            rep2 = asyncio.run(
                ppl_pre.run_score_pipeline(
                    in_p,
                    out_p,
                    tokenizer=tok,
                    tokenizer_sha256="tok_sha_mock",
                    template_sha256="tpl_sha_mock",
                    base_url="http://127.0.0.1:8000/v1",
                    api_key="DUMMY",
                    model="mock-model",
                    include_thinking=True,
                    batch_size=1,
                    http_post_fn=fake_http_post,
                )
            )
            self.assertEqual(rep2["rows"], 2)
            self.assertGreater(rep2["truncated_partial_bytes"], 0)
            self.assertEqual(calls, 2)

    def test_select_uuid_filtered_subset_2d_length_bucketing_and_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            subset_orig = td_p / "subset_orig.jsonl"
            scores_f = td_p / "full_shard_scores.jsonl"
            cands_f = td_p / "cands.jsonl"
            rep_f = td_p / "select_rep.json"
            ctx_f = td_p / "ctx.jsonl"

            orig_rows = []
            score_rows = [{"type": "metadata", "version": 2}]

            for i in range(4):
                uid = f"short-stem-{i}"
                orig_rows.append({
                    "uuid": uid,
                    "messages": [
                        {"role": "user", "content": f"Short problem {i}"},
                        {"role": "assistant", "reasoning_content": "Valid math...", "content": f"\\boxed{{{i}}}"},
                    ],
                })
                score_rows.append({"line": 10000 + i, "uuid": uid, "answer_tokens": 3, "ppl": 100.0 + i * 200.0})

            for i in range(4):
                uid = f"med-text-{i}"
                orig_rows.append({
                    "uuid": uid,
                    "messages": [
                        {"role": "user", "content": f"Medium problem {i}"},
                        {"role": "assistant", "reasoning_content": "Derivation...", "content": ("word " * 40).strip()},
                    ],
                })
                score_rows.append({"line": 20000 + i, "uuid": uid, "answer_tokens": 45, "ppl": 4.0 + i * 7.0})

            for i in range(3):
                uid = f"long-code-{i}"
                orig_rows.append({
                    "uuid": uid,
                    "messages": [
                        {"role": "user", "content": f"Long code problem {i}"},
                        {"role": "assistant", "reasoning_content": "Design...", "content": ("def f(): pass\n" * 80).strip()},
                    ],
                })
                score_rows.append({"line": 30000 + i, "uuid": uid, "answer_tokens": 360, "ppl": 2.0 + i * 3.0})

            for i in range(3):
                uid = f"tool-turn-{i}"
                orig_rows.append({
                    "uuid": uid,
                    "messages": [
                        {"role": "user", "content": f"Run query {i}"},
                        {
                            "role": "assistant",
                            "reasoning_content": "Invoke search.",
                            "content": "",
                            "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "search", "arguments": {"q": str(i)}}}],
                        },
                    ],
                })
                score_rows.append({"line": 40000 + i, "uuid": uid, "answer_tokens": 24, "ppl": 3.0 + i * 5.0})

            subset_orig.write_text("\n".join(json.dumps(r) for r in orig_rows) + "\n", encoding="utf-8")
            scores_f.write_text("\n".join(json.dumps(r) for r in score_rows) + "\n", encoding="utf-8")

            rc_sel = ppl_pre.main([
                "select",
                str(subset_orig),
                str(scores_f),
                "--top", "1",
                "--out", str(cands_f),
                "--report", str(rep_f),
            ])
            self.assertEqual(rc_sel, 0)
            rep = json.loads(rep_f.read_text(encoding="utf-8"))
            self.assertEqual(rep["total_eligible"], 14)
            self.assertEqual(rep["total_selected"], 4)

            cands = [json.loads(ln) for ln in cands_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            picked_uuids = {c["uuid"] for c in cands}
            self.assertEqual(picked_uuids, {"short-stem-3", "med-text-3", "long-code-2", "tool-turn-2"})
            self.assertTrue(all(c["triage_policy"] == "review_only_never_blind_delete" for c in cands))

            rc_ctx = ppl_pre.main([
                "context",
                str(subset_orig),
                str(cands_f),
                "--offset", "0",
                "--limit", "2",
                "--out", str(ctx_f),
            ])
            self.assertEqual(rc_ctx, 0)
            ctxs = [json.loads(ln) for ln in ctx_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(ctxs), 2)
            self.assertEqual(ctxs[0]["review_guidelines"]["allowed_verdicts"], ["ok", "issue", "uncertain"])
            self.assertIn("messages", ctxs[0]["original"])


class TestUniversalTaxonomyMapper(unittest.TestCase):
    def test_selftest_covers_3axis_c1_c6_m0_m4_and_zero_order_drift(self) -> None:
        st = utax.run_selftest()
        self.assertEqual(st["failed"], 0, f"Taxonomy selftest failures: {st['failures']}")
        self.assertEqual(st["covered_c1_c6_capabilities"], 6)
        self.assertEqual(st["covered_m0_m4_mechanisms"], 5)
        self.assertEqual(st["covered_l1_buckets"], 8)
        self.assertEqual(st["max_order_drift_pp"], 0.0)
        self.assertGreaterEqual(st["cohens_kappa_selftest"], 0.65)
        self.assertEqual(utax.main(["--selftest"]), 0)

    def test_3view_cli_order_stability_kappa_and_defect_queue(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            hle_f = td_p / "hle_sample.jsonl"
            code_gd_f = td_p / "code_graded.jsonl"
            code_ro_f = td_p / "code_rollouts.jsonl"
            vision_f = td_p / "vision_sample.jsonl"
            agent_f = td_p / "agent_sample.jsonl"
            kappa_f = td_p / "human_kappa.jsonl"
            defect_f = td_p / "defect_queue.jsonl"
            out_json = td_p / "overview.json"
            out_md = td_p / "overview.md"
            out_jsonl = td_p / "verdicts.jsonl"

            hle_rows = [
                {"uuid": "h1", "domain": "Physics", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 12000, "truncation_count": 0, "preds": ["0"], "item": {"gold": "42", "metadata": {"source_gold_verified": False}}},
                {"uuid": "h2", "domain": "Physics", "is_multimodal": True, "k": 4, "pass_count": 0, "avg_rtok": 2400, "truncation_count": 0, "preds": ["3.5"], "item": {"gold": "9.1", "images": ["a.png", "b.png"]}},
                {"uuid": "h3", "domain": "Biology/Medicine", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 2900, "truncation_count": 0, "preds": ["alpha"], "item": {"gold": "beta"}},
                {"uuid": "h4", "domain": "Chemistry", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 19000, "truncation_count": 0, "preds": ["17"], "item": {"gold": "53"}},
                {"uuid": "h5", "domain": "Math", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 11000, "truncation_count": 0, "preds": ["-13.6"], "item": {"gold": "13.6"}},
                {"uuid": "h6", "domain": "Humanities/Social Science", "is_multimodal": False, "k": 4, "pass_count": 0, "avg_rtok": 48900, "truncation_count": 3, "preds": [""], "item": {"gold": "7"}},
                {"uuid": "h7", "domain": "CS/AI", "is_multimodal": False, "k": 4, "pass_count": 2, "avg_rtok": 15000, "truncation_count": 0, "preds": ["5", "0", "5", "1"], "item": {"gold": "5"}},
                {"uuid": "h8", "domain": "Math", "is_multimodal": False, "k": 4, "pass_count": 4, "avg_rtok": 8500, "truncation_count": 0, "preds": ["9", "9", "9", "9"], "item": {"gold": "9"}},
            ]
            code_gd = [
                {"uuid": "c1", "id": "p1", "verify_mode": "executable_assert", "passed": False, "status": "failed", "stderr": "TypeError: expm() got an unexpected keyword argument 'check_finite'"},
                {"uuid": "c2", "id": "p2", "verify_mode": "executable_assert", "passed": False, "status": "no_code", "stderr": "no_code"},
                {"uuid": "c3", "id": "p3", "verify_mode": "executable_assert", "passed": True, "status": "passed", "stderr": ""},
                {"uuid": "c4", "id": "p4", "verify_mode": "executable_assert", "passed": False, "teacher_passed": False, "status": "failed", "stderr": "AssertionError"},
            ]
            code_ro = [
                {"synth_id": "p1", "finish_reason": "stop", "reasoning_tokens": 14000},
                {"synth_id": "p2", "finish_reason": "length", "reasoning_tokens": 65536},
                {"synth_id": "p3", "finish_reason": "stop", "reasoning_tokens": 39500},
                {"synth_id": "p4", "finish_reason": "stop", "reasoning_tokens": 12000},
            ]
            vision_rows = [
                {"uuid": "v1", "domain": "CS/AI", "k": 4, "pass_count": 4, "text_shortcut": True, "avg_rtok": 1200, "images": ["chart.png"]},
            ]
            agent_rows = [
                {"uuid": "a1", "passed": False, "identical_tool_retry_count": 4, "avg_rtok": 9000},
            ]
            kappa_rows = [
                {"human_primary_capability": "C1_perception_and_grounding", "model_primary_capability": "C1_perception_and_grounding"},
                {"human_primary_capability": "C2_domain_knowledge", "model_primary_capability": "C2_domain_knowledge"},
                {"human_primary_capability": "C3_formalization_and_decomposition", "model_primary_capability": "C3_formalization_and_decomposition"},
                {"human_primary_capability": "C4_reasoning_and_quantitative_precision", "model_primary_capability": "C4_reasoning_and_quantitative_precision"},
                {"human_primary_capability": "C5_executable_implementation", "model_primary_capability": "C5_executable_implementation"},
                {"human_primary_capability": "C6_compliance_and_calibration", "model_primary_capability": "C6_compliance_and_calibration"},
            ]

            hle_f.write_text("\n".join(json.dumps(r) for r in hle_rows) + "\n", encoding="utf-8")
            code_gd_f.write_text("\n".join(json.dumps(r) for r in code_gd) + "\n", encoding="utf-8")
            code_ro_f.write_text("\n".join(json.dumps(r) for r in code_ro) + "\n", encoding="utf-8")
            vision_f.write_text("\n".join(json.dumps(r) for r in vision_rows) + "\n", encoding="utf-8")
            agent_f.write_text("\n".join(json.dumps(r) for r in agent_rows) + "\n", encoding="utf-8")
            kappa_f.write_text("\n".join(json.dumps(r) for r in kappa_rows) + "\n", encoding="utf-8")

            rc = utax.main([
                "--spec", f"HLE-Mock:hle:{hle_f}",
                "--spec", f"Code-Mock:code:{code_gd_f}+{code_ro_f}",
                "--spec", f"Vision-Mock:vision:{vision_f}",
                "--spec", f"Agent-Mock:agent:{agent_f}",
                "--check-order-stability",
                "--check-kappa", str(kappa_f),
                "--extract-defect-queue", str(defect_f),
                "--out-json", str(out_json),
                "--out-md", str(out_md),
                "--out-jsonl", str(out_jsonl),
            ])
            self.assertEqual(rc, 0)

            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["overall"]["total_items"], 14)
            self.assertEqual(len(rep["per_benchmark"]), 4)
            self.assertEqual(rep["order_stability_audit"]["max_bucket_drift_pp"], 0.0)
            self.assertTrue(rep["order_stability_audit"]["passes_stability_gate"])
            self.assertTrue(rep["cohens_kappa_audit"]["passes_kappa_gate"])

            defects = [json.loads(ln) for ln in defect_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual({d["id"] for d in defects}, {"h1", "c4"})

            cap_hits = {r["capability"]: r["multilabel_count"] for r in rep["overall"]["view1_capability_profile"]}
            for cap in utax.CAPABILITY_ORDER:
                self.assertGreaterEqual(cap_hits[cap], 1, f"Expected >=1 multi-label hit in {cap}")
            self.assertGreaterEqual(len(rep["overall"]["view3_focal_problem_selection"]), 2)

            md = out_md.read_text(encoding="utf-8")
            self.assertIn("View 1: L1 Cross-Benchmark Capability Profile & Co-occurrence Matrix", md)
            self.assertIn("View 2: `L1 × Unified Subject` Cross-Benchmark Resonance & Gap Heatmap", md)
            self.assertIn("View 3: Focal-Problem Selection", md)
            self.assertIn("Per-Benchmark L1 Distribution Breakdown", md)


class TestScaffoldHygieneAndStopDPO(unittest.TestCase):
    def setUp(self) -> None:
        self.deep_cot = " ".join(
            f"Step {i}: Derive canonical Hamiltonian_{i} across mode_{i * 3 + 1} and check invariant_{i * 5 + 2} flux_{i * 7 + 3}."
            for i in range(60)
        )

    def test_selftest_cli_and_all_4_hygiene_layers(self) -> None:
        st = sh_dpo.run_selftest()
        self.assertTrue(st["passed"], f"Selftest failed: {st['failures']}")
        self.assertEqual(sh_dpo.main(["--selftest"]), 0)

        for leak_phrase in (
            "The hint makes clear that angular momentum is conserved.",
            "Following the spec, we decouple the two rate manifolds.",
            "From the note above, set boundary flux to zero.",
            "As the developer said, keep units in SI.",
            "We already derived this in thinker earlier.",
        ):
            iss = sh_dpo.check_4layer_scaffold_hygiene(
                f"{leak_phrase} {self.deep_cot}",
                "Final Answer: \\boxed{17}",
                raw_prompt="Calculate the dimensionless Biot modulus B.",
                is_rescued=True,
                thinking_tokens=800,
            )
            self.assertTrue(any("layer1_" in x for x in iss), f"Expected Layer 1 block for: {leak_phrase}, got {iss}")

        iss_native = sh_dpo.check_4layer_scaffold_hygiene(
            f"Applying the hint identity cos(theta) ~ 1 - theta^2/2 from the problem: {self.deep_cot}",
            "Final Answer: \\boxed{17}",
            raw_prompt="Find the oscillation frequency. Hint: Use cos(theta) ~ 1 - theta^2/2.",
            is_rescued=True,
            thinking_tokens=800,
        )
        self.assertEqual(iss_native, [])

        spec_bullets = [
            "Apply steady-state approximation to the bridging palladium complex.",
            "Convert reciprocal centimeter couplings into Joule energy units first.",
        ]
        iss_quote = sh_dpo.check_4layer_scaffold_hygiene(
            f'Recall "steady-state approximation to the bridging" in catalysis. {self.deep_cot}',
            "Final Answer: \\boxed{2.36e12}",
            raw_prompt="Compute the vibronic electron-transfer rate constant k.",
            stripped_spec_bullets=spec_bullets,
            is_rescued=True,
            thinking_tokens=900,
        )
        self.assertTrue(any("layer2_stripped_spec_quote" in x for x in iss_quote), f"Got {iss_quote}")

        iss_attr1 = sh_dpo.check_4layer_scaffold_hygiene(
            f"The prompt states that reciprocal centimeter couplings convert into Joule units. {self.deep_cot}",
            "Final Answer: \\boxed{2.36e12}",
            raw_prompt="Compute the vibronic electron-transfer rate constant k.",
            stripped_spec_bullets=spec_bullets,
            is_rescued=True,
            thinking_tokens=900,
        )
        self.assertTrue(any("layer2_" in x for x in iss_attr1), f"Got {iss_attr1}")

        iss_attr2 = sh_dpo.check_4layer_scaffold_hygiene(
            f"The provided text in the prompt includes generic statements about pie charts. {self.deep_cot}",
            "Final Answer: \\boxed{Dark blue}",
            raw_prompt="Which legend swatch represents the maximum slice?",
            stripped_spec_bullets=["Inspect legend RGB saturation values."],
            is_rescued=True,
            thinking_tokens=700,
        )
        self.assertTrue(any("layer2_" in x for x in iss_attr2), f"Got {iss_attr2}")

        for ack in (
            "They've provided several key statements that outline the PCB persistence mechanism.",
            "The user has also included context sentences framing the thermodynamic cycle.",
            "You've given key points regarding boundary conditions.",
            "key statements that outline the governing dynamics.",
        ):
            iss_l3 = sh_dpo.check_4layer_scaffold_hygiene(
                f"{ack} {self.deep_cot} Yielding 25.",
                "Final Answer: \\boxed{25}",
                raw_prompt="Compute the steady-state concentration ratio.",
                is_rescued=True,
                thinking_tokens=850,
            )
            self.assertTrue(any("layer3_paraphrased_spec_ack" in x for x in iss_l3), f"Missed L3 ack: {ack}")

            ok_router, why_router = router.check_trace_hygiene_and_consistency(
                {"prompt": "Compute the steady-state concentration ratio.", "gold": "25"},
                f"{ack} {self.deep_cot} Yielding 25.",
                "Final Answer: \\boxed{25}",
            )
            self.assertFalse(ok_router, f"Router failed to block L3 ack: {ack}")
            self.assertIn("paraphrased_spec_ack", why_router)

        rubric_prompt = "Explain multi-decadal hydrophobic PCB persistence in deep cold lakes."
        rubric_gold = "Thermal stratification between the epilimnion and hypolimnion restricts vertical mixing."

        iss_shallow = sh_dpo.check_4layer_scaffold_hygiene(
            "Brief thought mentioning epilimnion and hypolimnion thermal stratification." * 2,
            "Thermal stratification between the epilimnion and hypolimnion restricts vertical mixing.",
            raw_prompt=rubric_prompt,
            is_rescued=True,
            thinking_tokens=199,
            min_thinking_tokens=500,
            is_atomic_rubric=True,
            gold=rubric_gold,
        )
        self.assertTrue(any("layer4_shallow_thinking_tokens" in x for x in iss_shallow))

        iss_noun_drift = sh_dpo.check_4layer_scaffold_hygiene(
            self.deep_cot,
            "A two-box compartment model between surface water and benthic sediment explains PCB retention.",
            raw_prompt=rubric_prompt,
            is_rescued=True,
            thinking_tokens=920,
            min_thinking_tokens=500,
            is_atomic_rubric=True,
            gold=rubric_gold,
        )
        self.assertTrue(any("layer4_rubric_" in x for x in iss_noun_drift), f"Expected noun drift block, got {iss_noun_drift}")

        iss_clean_rubric = sh_dpo.check_4layer_scaffold_hygiene(
            self.deep_cot,
            "Persistent thermal stratification separates the warm epilimnion from the cold hypolimnion, suppressing vertical mixing.",
            raw_prompt=rubric_prompt,
            is_rescued=True,
            thinking_tokens=920,
            min_thinking_tokens=500,
            is_atomic_rubric=True,
            gold=rubric_gold,
        )
        self.assertEqual(iss_clean_rubric, [])

    def test_audit_rescued_cli_with_sibling_auto_swap_and_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_f = td_p / "rescued_in.jsonl"
            specs_f = td_p / "specs.jsonl"
            sibs_f = td_p / "siblings.jsonl"
            clean_f = td_p / "clean.jsonl"
            rej_f = td_p / "rejected.jsonl"
            rep_f = td_p / "report.json"

            specs_rows = [
                {
                    "uuid": "u-swap-1",
                    "spec_bullets": ["Balance steady-state intermediate palladium manifold fluxes."],
                },
                {
                    "uuid": "u-reject-2",
                    "spec_bullets": ["Compare seasonal thermocline stratification across lake layers."],
                },
            ]
            rescued_in = [
                {
                    "uuid": "u-swap-1",
                    "raw_prompt": "Compute turnover rate k.",
                    "gold": "42",
                    "messages": [
                        {"role": "user", "content": "Compute turnover rate k.\n\nBalance steady-state intermediate palladium manifold fluxes."},
                        {
                            "role": "assistant",
                            "reasoning_content": f'The prompt states "steady-state intermediate palladium manifold". {self.deep_cot} k=42.',
                            "content": "Final Answer: \\boxed{42}",
                        },
                    ],
                    "metadata": {"selected_rtok": 780, "sample_idx": 0},
                },
                {
                    "uuid": "u-reject-2",
                    "raw_prompt": "Explain PCB persistence in deep cold lakes.",
                    "verify_track": "atomic_rubric",
                    "gold": "Thermal stratification between epilimnion and hypolimnion limits vertical mixing.",
                    "messages": [
                        {"role": "user", "content": "Explain PCB persistence in deep cold lakes."},
                        {
                            "role": "assistant",
                            "reasoning_content": f"They've provided several key statements that outline the model. {self.deep_cot}",
                            "content": "Water and sediment exchange governs persistence.",
                        },
                    ],
                    "metadata": {"selected_rtok": 199, "sample_idx": 0},
                },
            ]
            sibling_rows = [
                {
                    "uuid": "u-swap-1",
                    "sample_idx": 2,
                    "passed": True,
                    "finish_reason": "stop",
                    "reasoning_tokens": 1200,
                    "reasoning_content": f"{self.deep_cot} Longer clean derivation yielding k = 42.",
                    "content": "Final Answer: \\boxed{42}",
                },
                {
                    "uuid": "u-swap-1",
                    "sample_idx": 1,
                    "passed": True,
                    "finish_reason": "stop",
                    "reasoning_tokens": 810,
                    "reasoning_content": f"{self.deep_cot} Shortest clean derivation yielding k = 42.",
                    "content": "Final Answer: \\boxed{42}",
                },
            ]

            specs_f.write_text("\n".join(json.dumps(r) for r in specs_rows) + "\n", encoding="utf-8")
            in_f.write_text("\n".join(json.dumps(r) for r in rescued_in) + "\n", encoding="utf-8")
            sibs_f.write_text("\n".join(json.dumps(r) for r in sibling_rows) + "\n", encoding="utf-8")

            rc = sh_dpo.main([
                "audit-rescued",
                "--input", str(in_f),
                "--specs-jsonl", str(specs_f),
                "--sibling-rollouts", str(sibs_f),
                "--clean-out", str(clean_f),
                "--rejected-out", str(rej_f),
                "--min-thinking-tokens", "500",
                "--report", str(rep_f),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(rep_f.read_text(encoding="utf-8"))
            self.assertEqual(rep["clean_admitted"], 1)
            self.assertEqual(rep["swapped_to_clean_sibling"], 1)
            self.assertEqual(rep["rejected_count"], 1)

            clean_rows = [json.loads(ln) for ln in clean_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(clean_rows), 1)
            self.assertEqual(clean_rows[0]["uuid"], "u-swap-1")
            self.assertEqual(clean_rows[0]["messages"][0]["content"], "Compute turnover rate k.")
            self.assertEqual(clean_rows[0]["metadata"]["hygiene_audit"]["swapped_to_sample_idx"], 1)

    def test_build_stop_dpo_cli_truncation_and_bloat_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_f = td_p / "passk.jsonl"
            out_dual = td_p / "dpo_dual.jsonl"
            out_swift = td_p / "dpo_swift.jsonl"
            rep_f = td_p / "dpo_rep.json"

            rows = [
                {
                    "uuid": "dpo-trunc-001",
                    "domain": "physics",
                    "prompt": "Derive resonance energy E0.",
                    "gold": "13.6",
                    "rollouts": [
                        {
                            "sample_idx": 0,
                            "passed": True,
                            "finish_reason": "stop",
                            "reasoning_tokens": 950,
                            "reasoning_content": f"{self.deep_cot} Longer valid pass E0 = 13.6.",
                            "content": "Final Answer: \\boxed{13.6}",
                        },
                        {
                            "sample_idx": 1,
                            "passed": True,
                            "finish_reason": "stop",
                            "reasoning_tokens": 620,
                            "reasoning_content": f"{self.deep_cot} Shortest valid pass E0 = 13.6.",
                            "content": "Final Answer: \\boxed{13.6}",
                        },
                        {
                            "sample_idx": 2,
                            "passed": False,
                            "finish_reason": "length",
                            "reasoning_tokens": 49152,
                            "reasoning_content": "Potential unit issue: wait, let me re-check prefactor. " * 120,
                            "content": "",
                        },
                    ],
                },
                {
                    "uuid": "dpo-bloat-002",
                    "domain": "chemistry",
                    "prompt": "Find equilibrium constant K.",
                    "gold": "9",
                    "rollouts": [
                        {
                            "sample_idx": 0,
                            "passed": True,
                            "finish_reason": "stop",
                            "reasoning_tokens": 500,
                            "reasoning_content": f"{self.deep_cot} Direct free-energy balance gives K = 9.",
                            "content": "Final Answer: \\boxed{9}",
                        },
                        {
                            "sample_idx": 1,
                            "passed": False,
                            "finish_reason": "stop",
                            "reasoning_tokens": 1400,
                            "reasoning_content": " ".join(
                                f"Detour_{j}: exploring superfluous branch_{j * 3 + 1} with sign offset_{j * 5 + 2}."
                                for j in range(120)
                            ),
                            "content": "Final Answer: \\boxed{3}",
                        },
                    ],
                },
                {
                    "uuid": "dpo-clean-003",
                    "domain": "math",
                    "prompt": "Compute 6 * 7.",
                    "gold": "42",
                    "rollouts": [
                        {
                            "sample_idx": i,
                            "passed": True,
                            "finish_reason": "stop",
                            "reasoning_tokens": 300,
                            "reasoning_content": f"{self.deep_cot} Product is 42.",
                            "content": "Final Answer: \\boxed{42}",
                        }
                        for i in range(2)
                    ],
                },
            ]
            in_f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            rc1 = sh_dpo.main([
                "build-stop-dpo",
                "--input", str(in_f),
                "--output", str(out_dual),
                "--min-bloat-ratio", "2.0",
                "--dpo-format", "dual",
                "--report", str(rep_f),
            ])
            self.assertEqual(rc1, 0)
            rep = json.loads(rep_f.read_text(encoding="utf-8"))
            self.assertEqual(rep["stop_dpo_pairs_built"], 2)

            pairs = {
                r["uuid"]: r
                for r in (json.loads(ln) for ln in out_dual.read_text(encoding="utf-8").splitlines() if ln.strip())
            }
            self.assertEqual(set(pairs.keys()), {"dpo-trunc-001", "dpo-bloat-002"})
            self.assertEqual(pairs["dpo-trunc-001"]["metadata"]["chosen_sample_idx"], 1)
            self.assertEqual(pairs["dpo-trunc-001"]["metadata"]["pair_type"], "length_truncation_loop")
            self.assertEqual(pairs["dpo-bloat-002"]["metadata"]["pair_type"], "bloated_failed_overthinking")
            self.assertGreaterEqual(pairs["dpo-bloat-002"]["metadata"]["bloat_ratio"], 2.0)

            rc2 = sh_dpo.main([
                "build-stop-dpo",
                "--input", str(in_f),
                "--output", str(out_swift),
                "--dpo-format", "swift",
            ])
            self.assertEqual(rc2, 0)
            swift_rows = [json.loads(ln) for ln in out_swift.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(swift_rows), 2)
            self.assertIn("rejected_response", swift_rows[0])
            self.assertNotIn("chosen", swift_rows[0])


class TestWidescreenPureChartReport(unittest.TestCase):
    def test_widescreen_report_selftest_and_cli_hygiene_gate(self) -> None:
        st = wrep.run_selftest()
        self.assertTrue(st["passed"], f"Widescreen report selftest failed: {st}")
        self.assertEqual(wrep.main(["--selftest"]), 0)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tmpl_p = td_p / "metrics.json"
            out_p = td_p / "site" / "index.html"
            self.assertEqual(wrep.main(["--write-template", str(tmpl_p), "--out-html", str(out_p)]), 0)
            html_txt = out_p.read_text(encoding="utf-8")
            self.assertIn("max-width: 1420px", html_txt)
            self.assertIn("Qwen3.8-Next", html_txt)
            self.assertIn("Kimi-3.1", html_txt)
            self.assertIn("DeepSeek", html_txt)
            self.assertIn("360 题官方 65K 抽样外推", html_txt)
            self.assertIn("20 题自造新题闭卷验质", html_txt)

            bad = json.loads(tmpl_p.read_text(encoding="utf-8"))
            bad["deliverables"][0]["rel_path"] = "/" + "mnt/data/internal/dataset.jsonl"
            bad_p = td_p / "bad_metrics.json"
            bad_p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                wrep.main(["--metrics-json", str(bad_p), "--out-html", str(td_p / "bad.html")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
