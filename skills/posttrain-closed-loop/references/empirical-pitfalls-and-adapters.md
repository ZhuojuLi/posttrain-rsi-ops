# Empirical Pitfalls, Hard Gates & Pluggable Domain Adapters

> Distilled from controlled empirical validation across 5,479 scientific coding Thinking-SFT trajectories, 720 multi-disciplinary HLE & multimodal STEM items, 500+ offline Docker & sibling-gold negative-control runs, 99,631 prompt-logprob PPL records, and 15,429 multi-domain benchmark stems.

---

## 1. Five High-Impact Empirical Traps Intercepted Before Production

| Trap ID | Failure Mechanism Observed in Raw Audits | Quantitative Blast Radius | Enforced Countermeasure in `posttrain-closed-loop` |
| :--- | :--- | :--- | :--- |
| **Trap 1: Silent `<think>` Wiping at 2,048 Tokens** | Legacy SFT preprocessors defaulting to `filter_overlong_thinking: true` + `max_thinking_tokens: 2048` + `show_overlong_thinking: false` overwrite every long chain into `<think>\n\n</think>` (`loss=False`), plus crash with `KeyError: 'tools'` when `"tools"` is omitted. | Silently wiped **10/10 (100%)** real scientific coding chains (`8.5K–73.8K` chars) and ~100% of frontier STEM derivations (`avg_rtok ~ 31.8K`). | `swift_prep_and_audit.py` enforces `max_thinking_tokens >= 4096` (default **`65536`**), explicit `--overlong-policy {error,drop,flag}` (never writes silent empty `<think></think>`), and safe `record.get("tools") or []`. |
| **Trap 2: Bare-Short-Answer PPL Loss Downweighting & Line-Index Drop** | Computing prompt-logprob PPL after stripping `<think>` (`enable_thinking=False`), downweighting `loss_scale` when `ppl > 2.0`, and enforcing `score.line == original.line` when joining filtered subsets. | Weakly correlated with 5-dim quality (`Spearman = -0.1102`), **strongly anti-correlated with answer length (`Spearman = -0.7071, p = 0`)**: downweights **50.6%** (`10,487/20,737`) of `5/5/5/5/5` STEM items and **95.2%** of 1–10 token `\boxed{}` answers (exact 3-token answer `((7))` scored `PPL = 679.32`), while strict line matching silently dropped **99,630 / 99,632** filtered scores. | `swift_prep_and_audit.py` blocks bare-short-answer PPL downweighting; `ppl_anomaly_prescreen.py` conditions answers on `<think>` (`--include-thinking`), joins strictly by `uuid`, and stratifies across `turn_type x length_bucket` (`short_<=16tok / medium_17_256tok / long_>256tok`) solely for `ok \| issue \| uncertain` anomaly triage. |
| **Trap 3: Matrix/Import 13-gram False Positives & Multimodal Blindspot** | Punctuation-stripping normalization turns `np.array([[0,1,1],[0,1,0],...])` into `0 1 1 0 1 0...` 13-grams, while `isinstance(content, str)` skips OpenAI/Anthropic multimodal list-of-blocks `content`. | Flagged **`52 / 5,479` (`0.95%`)** clean scientific coding items—**52/52 (100%) false positives** (`51` digit/1-char matrix sequences + `1` `import pandas as pd import numpy as np...` header)—while missing multimodal list prompts completely. | `decontaminate_v2.py` exempts low-entropy numeric/1-char/LaTeX 13-grams (`>=70%` math tokens) and Python import headers (`52 -> 0` FPs on `5,479` rows) while recursively extracting multimodal `text` blocks. |
| **Trap 4: Dirty Community Golds, Toy Distillations & Mocked Globals** | Trusting surface metadata (`verifier_passed=True`, `quality_score >= 9.0`, or `50/50` sandbox pass) without opening raw problems or checking gold alignment. | • Toy synthetic corpus: `3,918/3,918` trivial fixtures + `59/191` `FileNotFoundError` tool runs marked `verifier_passed=True`.<br>• Mocked repo-glue corpus: `15/200 (7.5%)` leaked full solution code in prompt; `117/200` patched `__globals__`.<br>• Physics bilingual corpus: `100/1,224 (8.2%)` numeric answers misaligned with `solution`.<br>• Community VQA: `~33%` bad golds; feeding candidate wrong answers to an LLM judge causes **`76%` (`31/41`) self-bias acceptance**. | Mandatory raw-sample inspection (`>= 8` rows/source) + **Blind Independent Teacher Solve** on `0/4` dead-zone items before rescue + **Perturbed/Sibling-Gold Negative Control (`< 1%` false-accept)** on every verifier. |
| **Trap 5: Multimodal "Lazy Reading" (`2.1K–5.3K` vs `21K–37K` tok) & MCQ-to-Short-Answer Cliff** | Multimodal reasoning models skip visual transcription and guess prematurely (`median 2.1K–2.7K` `rtok` with `0` truncations vs `17.5K–22.3K` text-only, `-21.5%` accuracy cliff); `26.0%` (`39/150`) of raw multimodal benchmarks are solvable without the image; MCQ option elimination hides final-step sign/unit fragility. | Multimodal accuracy drops `-21.5%` vs text (`20.0%` in BioMed vision); 4-option MCQ `Pass@4 >= 1/4` admits `1 - (3/4)^4 = 68.4%` random guesses as fake RLVR items. | **Text-Only Blind Shortcut Filter** (`images=[]`) + **Mandatory 3-Part Visual-Evidence Preamble** (`+45.1%` active `rtok` lift) + **Option-Stripping (`MCQ -> Open Short-Answer`)** + **`k=16` Exact Binomial Chance Filter (`p < 0.10`)**. |

---

## 2. The 4 Pluggable Domain Adapters (One Core Loop across Code, STEM/HLE, Vision, 3D & Agents)

Keep the 6-stage closed loop invariant (`Decontaminate & Freeze Proxy-Dev -> Source & Shortcut Gate -> Pass@k Competence Sweep -> 0/k Arm A v2 4-Layer Rescue + 1..k-1/k 50:50 SFT/RLVR Split + Stop-DPO -> D² Diversity Curation -> Safe Swift Prep & Token Audit`) and swap only four lightweight domain hooks:

### Adapter 1 — Source Risk Tiering & Modality/Protocol Shortcut Filter
- **Tiering**: Classify sources into `program_synth` (trusted by construction), `official_exam` (trusted), and `community_scraped` (untrusted until independently reproduced above chance or blind-verified by a cross-family teacher).
- **Vision / Multimodal**: Run 1 pass **without the image** (`images=[]`); drop any item solved accurately from text priors alone (`dropped_text_shortcut`, empirically `26.0%` of raw multimodal STEM pools). Reject `qa_pair_type == "unanswerable"`.
- **MCQ Up-Conversion**: Strip options on calculation and unique-entity stems (`is_calculation == True`) to train genuine short-answer derivation; retain options only on inherently comparative stems (`"Which of the following statements is false?"`).
- **Scientific Code (`exec-assert`)**: Enforce AST Stub-mutation (`return None` must fail `test_suite`) and `>= 6` analytical/invariant assertions so trivial stubs never pass.

### Adapter 2 — Multi-Track Deterministic Verifier + `< 1%` Negative Control
- **Track 1 (Programmatic / CAS Oracle)**: Module-isolated Python `test_suite` execution (`__name__ = "candidate_solution"`, capturing `err[-800:]` traceback tails) or symbolic CAS equivalence (`typed_verifier.py` `symbolic_cas` via SymPy + AST multi-point evaluation) while keeping student outputs tool-free when target evals forbid tools.
- **Track 2 (Typed Short-Answer Rules)**: `typed_verifier.py` strict dispatch across `mcq`, `integer` (zero tolerance on counting questions), `numeric` (`max(2% rel, 3% * (axis_y_max - axis_y_min), 5% chart)`), `numeric_expr`, `tuple`, `set`, `sequence`, and negation-guarded `short_str` (`<= 6` words).
- **Track 3 (Weighted Atomic Rubric)**: `verify_atomic_rubric` over structured `Essential Criteria` (`weight`, `essential`, `required_keywords` / `anchor_regex` / `forbidden_keywords` + `temperature=0, thinking=disabled` deterministic criterion judge) for non-numeric BioMed, engineering, and humanities problems.
- **Mandatory Gate**: Run `--neg-control` (sibling-gold swap or AST return perturbation `* 1.15 + 0.05`) and require **`false_accept_rate < 0.01`** (empirically `0 / 882 = 0.00%` on 3-track HLE pilot) before admitting items to SFT or RLVR.

### Adapter 3 — 4-Layer Stripped-Scaffold Zero-Trace Gate (`scaffold_hygiene_and_stop_dpo.py audit-rescued`)
- **Never use Raw-Label rewriting (`Arm B`)**: Feeding reference answers/code to the student collapses `<think>` length by `-98%`, leaks `"reconstruct"` in `80%` of traces, and degrades downstream NLL.
- **Why Naive `"hint"` Regexes Are Insufficient**: In empirical multi-disciplinary `0/4` `Arm A v2` rescue, `8 / 29` (`27.6%`) trajectories passing basic `hint` regexes + blind consistency still contained subtle stripped-scaffold traces (verbatim 4-gram quotes of stripped bullets, `"The provided text in the prompt includes..."`, paraphrased `"They've provided several key statements..."`, or shallow `< 200`-token rubric drift substituting `water/sediment` for `epilimnion/hypolimnion`).
- **Enforced 4-Layer Deterministic Gate (`audit-rescued`)**:
  1. **Layer 1 (Stem-Absent Scaffold Words)**: Block general meta/brand leaks plus stem-absent `\bhints?\b|\bspecs?\b|\bnotes?\b|developer\s+said|\bin\s+thinker\b` (while allowing stem-native `"Hint:"` paragraphs already present in official Olympiad prompts).
  2. **Layer 2 (Stripped-Spec 4-Gram & Attribution Index)**: Index all substantive 4-grams of stripped `spec_bullets` (minus stem-native 4-grams) and block any verbatim quote, unquoted `>= 6`-word copied span, or prompt-attribution clause (`the prompt says/states/includes`, `provided text in the prompt`).
  3. **Layer 3 (Paraphrased Spec-Presence Acknowledgment)**: Block indirect acknowledgments that extra context/framing was supplied (`(?:they've|user has|you've|user) (?:also )?(?:provided|included|given) ... (?:statements|points|outline|context|sentences)`, `key statements that outline`).
  4. **Layer 4 (`min_thinking_tokens >= 500` + `atomic_rubric` Gold Domain-Noun Anchor + Sibling Auto-Swap)**: Enforce `thinking_tokens >= 500` on rescued `0/k` traces, verify primary Gold domain nouns (absent from the raw prompt) appear in `atomic_rubric` responses, ensure saved `user` prompts match the closed-book stem byte-for-byte, and automatically swap to the shortest clean passing sibling rollout when available.

### Adapter 4 — Orthogonal Anti-Collapse Curation & Zero-Overlap Competence Routing
- **Strict Zero Overlap**: Freeze `Proxy-Dev` SHA256 lockfile before mining. Split `1..(k-1)/k` boundary items **50 / 50 by deterministic `uuid` SHA256 hash** so `UUID(SFT) ∩ UUID(RLVR) = ∅` and `PromptSHA(SFT) ∩ PromptSHA(RLVR) = ∅`.
- **D² Coreset Fidelity**: Cap `k/k` easy anchors at `<= 10%` of SFT main and curate coresets with `partition_and_d2_curate.py d2-sample`, verifying hidden-attribute Total Variation drift **`TV < 0.043`** (`< 0.05` hard ceiling) and `100%` deterministic replay via `verify-replay`.

---

## 3. Bidirectional Multimodal / Text Thinking Calibration & Zero-Cost `Stop-DPO`

Hybrid reasoning models exhibit **opposite thinking-budget pathologies across modalities**:
1. **Multimodal Under-Thinking Cliff (`median ~2.1K` vs `~22.3K` `rtok` on text, `0%` truncations)**:
   - Without structural guidance, vision-language rollouts skip coordinate/legend transcription and guess early (e.g., mistaking tree edge roles like `NUCLEUS` for leaf nodes or confusing adjacent legend swatches).
   - **Calibration**: Enforce a 3-stage cognitive structure in multimodal system prompts and `<think>` traces: `1. Visual Evidence Inventory (axes, units, scales, ticks, legends, edge/node labels, landmark coordinates) -> 2. Domain Principles & Step-by-Step Derivation -> 3. Dimensional & Sanity Check`. Empirically lifts active multimodal thinking tokens by **`+45.1%`** while eliminating premature guessing.
2. **Text & Scientific-Code Overthinking / Rumination Loops (`49K–65K` Token Truncation)**:
   - On hard text STEM and scientific coding items, `40%–60%` of failing rollouts derive the right governing equations early, then spiral into `1,000+` `"Potential issue: wait, let me re-check..."` self-doubt loops until hitting `finish_reason == "length"`.
   - **Calibration & Zero-Cost `Stop-DPO` (`scaffold_hygiene_and_stop_dpo.py build-stop-dpo`)**:
     - Select the **shortest verified zero-leak trace** for SFT (`-39%` to `-80%` CoT bloat compression on rescued `0/4` and `>25K` `4/4` items).
     - Harvest **zero-extra-GPU `Stop-DPO` preference pairs** directly from existing `Pass@k` or rescue rollouts on the exact same `uuid` and closed-book prompt: pair `chosen` (shortest verified clean `stop` trace) against `rejected` (same-item `finish_reason == "length"` unclosed-`<think>` truncation or `>= 2.0x` bloated failed rollout).

---

## 4. Zero-Self-Bias Degraded-WAN Intranet Fallback & `--phase gpu` Immediate GPU Teardown Protocol

When external WAN connectivity to cross-family teacher APIs degrades or drops while dedicated intranet GPU inference nodes remain online, enforce three hard operational rules:
1. **Zero Self-Bias Under Degraded Network**:
   - **Never** fall back to showing candidate Gold answers to the student model for confirmation or answer-conditioned rationalization (`~76%` false-confirmation self-bias on mislabeled community items).
   - Partition `0/k` dead-zone items strictly by provenance: run closed-book `Arm A v2` rescue **only** on pre-verified / trusted-Gold items (or multimodal items whose Gold is independently reproduced blind via a 2-pass objective visual-grid transcription solve with `0` Gold exposure), and route all unverified `0/k` items into `pending_blind_teacher_quarantine.jsonl` until external cross-family blind teacher access is restored.
2. **Dynamic Queue-Guard Shedding on Shared Endpoints**:
   - Poll `/metrics` (`num_requests_running`, `num_requests_waiting`, KV-cache preemptions) before dispatching batches; dynamically shed overloaded shared endpoints so background production traffic is never starved and tail latency never stalls the sweep.
3. **Two-Phase Execution (`--phase gpu` vs. `--phase cpu-judge`) & Immediate Dedicated-GPU Teardown**:
   - Decouple pipeline scripts into `--phase gpu` (all student/judge GPU inference with `fcntl.flock` crash-safe JSONL checkpointing) and `--phase cpu-judge` (offline 4-layer scaffold hygiene audit, sibling auto-swap, `Stop-DPO` pair building, D² coreset sampling, tokenizer pre-flight, and standalone verifier packaging).
   - **The instant `--phase gpu` exits, tear down dedicated GPU servers and programmatically verify `0 MiB` VRAM usage (`FREE`)** across every dedicated GPU *before* running `--phase cpu-judge` or writing final reports.

---

## 5. Four-Source Anti-Homogeneity Scaling, `+50pt` Acceptance Calibration & `16:9` Pure-Chart Reporting

1. **Golden Acceptance Discrimination Calibration (`Qwen3.8-Next 34.5%` vs `Kimi-3.1 85.0% / DeepSeek 87.0%`)**:
   - Independent baseline acceptance on the `5,479`-row scientific coding pack established the target teachable zone: **Student `Pass@1 ~ 30%–38%` (`34.5%`) vs. Frontier Teachers `>= 85%` (`85.0% / 87.0%`)**, opening a **`+50.5pt ~ +52.5pt` net discrimination gap** with `0 / 500 = 0.00%` perturbed-Gold false accepts.
2. **Four-Source Heterogeneous Scaling & `20% : 55% : 25%` Difficulty Pyramid**:
   - Never scale to `10K+` by repeatedly mutating a small internal seed set or packing `100%` unsolvable `0/4` problems (which shifts token-length priors and harms base calibration).
   - Combine **4 orthogonal sources** (External Public High-Difficulty STEM, Introspected Multi-Library/Sub-Topic Synthesis capped at `<= 35/topic`, Stock Long-Tail Deterministic-Verifier Upgrades, and **`~18%–20%` Proven `4/4` Fast-Clean `<= 14.5K` On-Policy Student Anchors**) forming a **`20% Anchor : 55% Overthink/Boundary ZPD : 25% Hard Blindspot`** pyramid, gated by **Prompt Embedding Cosine `<= 0.85` + Normalized AST Jaccard `<= 0.80`**.
3. **`16:9` Widescreen Single-Column 5-Chart Executive Reporting (`scripts/render_widescreen_report.py`)**:
   - For projector reviews (`1920×1080`), eliminate multi-column small-card walls, top KPI text boxes,prose summary paragraphs, and academic order-drift side-tracks; use `max-width: 1420px` + wide `SVG viewBox="0 0 1240 ..."` across 5 sequential charts (`Acceptance & CoT Compression -> External Benchmarks vs. 4-Rung Main-Track Gap-Amplification Ladder [separating 360-item pool extrapolation from 20-item 100%-teacher self-synth proof and final +52.5pt pack] -> Validation Waterfall -> 4-Quadrant Routing -> C1..C6 Capability Heatmap`).
