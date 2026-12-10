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
import swift_prep_and_audit as sprep  # noqa: E402
import typed_verifier as tver  # noqa: E402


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
