---
name: code-corpus-sft-refinery
description: >-
  End-to-end refinery turning a noisy raw/synthetic code-problem corpus (10K-100K rows with reference solutions)
  into tokenizer-validated Thinking SFT datasets, brand/tag-gated splits, and hard-failure analysis pools.
  Use when cleaning a raw code dataset, running 1x student sweeps, auditing toxic problems/labels,
  screening with multiple no-think judges, distilling teacher reasoning traces, or verifying SFT code outputs.
---

# Code Corpus SFT Refinery（原始代码题库清洗 → 毒题复筛 → 教师蒸馏 → 跨家族验收闭环）

将杂乱的大规模合成/公开科研编程题库（带参考 Label）精炼为可直接进 Megatron-SWIFT 的高质量 Thinking SFT 训练集与双错硬骨头池。全部脚本均支持任意 OpenAI 兼容端点与 Responses API，通过 CLI 参数或 `.env` 注入凭据与服务地址。

> **与兄弟 Skill 边界（不重叠、无缝串联）**：
> - **本 Skill**：面向**已有大规模原始代码题库（10K–100K 条）**的沙盒清洗、学生 1× 扫题、人工深查定标、多模型关思考毒题复筛/捞回、强教师高思考重写蒸馏与跨家族验收入库。
> - 从干净 Benchmark 抽失效骨架**新造题** + 75/25 盲测放行 → [sft-gap-distill-loop](../sft-gap-distill-loop/SKILL.md)
> - 最终监督 token 混配与多机 Megatron-SWIFT 训练 → [base-preserving-sft-mix](../base-preserving-sft-mix/SKILL.md) / [swift-megatron-sft](../swift-megatron-sft/SKILL.md)
> - 单次故障或退步的深层取证 → [root-cause-forensics](../root-cause-forensics/SKILL.md)

---

## 资产清单（全部开箱即用）

| 阶段 | 文件 | 作用 |
|---|---|---|
| 实测避坑与基准 | [references/pitfalls-and-benchmarks.md](references/pitfalls-and-benchmarks.md) | 10 条实战避坑、关思考参数对齐表、60 题黄金基准横评与分桶纯度数据 |
| Stage 1 清洗 | [scripts/validate_code_corpus.py](scripts/validate_code_corpus.py) | 隔离沙盒 Label 实跑 + 题面防泄漏/合成前言裁切 + AST 元信息抽取 |
| Stage 2 扫题 | [scripts/sweep_student_sse.py](scripts/sweep_student_sse.py) | 多推理端点轮询交错 SSE 流式扫题（支持 `--endpoint`/`--endpoints-json` 与断点续跑） |
| Stage 3 裁判 | [scripts/exec_and_judge_untruncated.py](scripts/exec_and_judge_untruncated.py) | 低争抢沙盒执行（`--sandbox-jobs 24`）+ 反引号符号抽取 + 双边无截断裁判 + 跨家族 8K 校准 |
| Stage 5 筛毒 | [scripts/screen_toxic_multimodel.py](scripts/screen_toxic_multimodel.py) | 兼容 Chat Completions 与 Responses API 的多模型关思考筛毒与跨模型捞回 |
| Stage 6 蒸馏 | [scripts/distill_teacher_sse.py](scripts/distill_teacher_sse.py) | 高思考 SSE 教师蒸馏（`/v1/models` 预检、零泄漏纯题面输入、全思维链抓取） |
| Stage 7 验收 | [scripts/verify_and_export_sft.py](scripts/verify_and_export_sft.py) | 沙盒实跑 + 跨家族独立核验 + 品牌/标签/前言卫生门控 + 真 Tokenizer 校验与三分流导出 |

---

## 标准 7 步精炼 SOP

> **硬前置纪律**：执行前必读 [references/pitfalls-and-benchmarks.md](references/pitfalls-and-benchmarks.md)。绝不凭聚合报错表下归因结论，绝不盲信原始合成题库的 `label.py` 作为 SFT 验收真值。

### Stage 1｜隔离沙盒 Label Validation 与题面清洗
- 构建/复用离线科学计算 Python 3.12 镜像（`--network none --read-only --cap-drop ALL --security-opt no-new-privileges`, `RLIMIT_AS=3GiB`, `MPLBACKEND=Agg`, 线程 env=1）。
- 全量实跑参考 Label，剔除报错/超时/缺非标依赖项；清洗题面元信息、长代码泄漏与 **`## Problem Description` 之前的合成前言**（如 `"Let's craft a problem inspired by the provided snippet..."`）。
- **去污防误杀**：13-gram 去污后必须抽查 Top 命中 n-gram，防止短 LaTeX 物理公式（如 Lennard-Jones / Velocity Verlet）误杀干净题。

```bash
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --user "$(id -u):$(id -g)" --cpus 32 --memory 64g --tmpfs /tmp:rw,size=16g,mode=1777 \
  -v "$WORK:/work:rw" -v "$RAW_DIR:/raw:ro" -v "$SKILL_SCRIPTS:/scripts:ro" \
  code-sandbox:local \
  python3 /scripts/validate_code_corpus.py \
    --input /raw/problems.jsonl --out-dir /work/validation --jobs 24 --timeout 15 --strip-preamble
```

### Stage 2｜20 题探针 + 学生 1× 多端 SSE 流式扫题
- **先跑 20 题探针**：测单题均输出 token、耗时与多节点负载均衡；1× 诊断扫题优先用 `reasoning_effort="medium"`（比 `xhigh` 快 ~3.4×，防阻塞超时）。
- **强制 SSE 流式 + 交错轮询**：`stream=True` + `stream_options={"include_usage": true}`（`chunk_timeout=120s`, `wall_timeout=900s`），多推理实例通过 `--endpoint` 或 `--endpoints-json` 交错拉满吞吐。

```bash
python3 skills/code-corpus-sft-refinery/scripts/sweep_student_sse.py \
  --input "$WORK/validation/usable_problems.jsonl" \
  --output "$WORK/student_sweep/rollouts.jsonl" \
  --endpoint "node1=http://127.0.0.1:8000/v1|student-model|STUDENT_API_KEY|32" \
  --reasoning-effort medium --max-tokens 65536 --temperature 1.0 --top-p 0.95 --top-k 20
```

### Stage 3｜低争抢沙盒实跑 + 双边无截断裁判 + 跨家族校准
- 沙盒实跑并发控制在 **`--sandbox-jobs 24`**（勿开过高并发制造 CPU 争抢假超时）。
- **严苛符号抽取**：提取 `required_symbols` 必须限定反引号 `` `Sym` `` 或显式 `def/class` 签名，**严禁裸 `\bSym\b` 正则**匹配普通英文词（会制造 ~78% 假阴性）。
- **无截断双边裁判**：严禁 `[:9000]` 截断代码；重判纠偏必须同时覆盖原判 True 与 False；跨家族思考校准默认 `max_tokens=8192`。

```bash
python3 skills/code-corpus-sft-refinery/scripts/exec_and_judge_untruncated.py \
  --problems "$WORK/validation/usable_problems.jsonl" \
  --rollouts "$WORK/student_sweep/rollouts.jsonl" \
  --out-dir "$WORK/eval" --sandbox-jobs 24 \
  --judge-base-url "$JUDGE_BASE_URL" --judge-model "$JUDGE_MODEL" --judge-workers 32 \
  --calibrate-cross-family 200 --cal-base-url "$CAL_BASE_URL" --cal-model "$CAL_MODEL"
```

### Stage 4｜分层人工取证核查（烧教师 API 前的硬卡点）
- 按 6 类错因（公式指定符号 / 公式开放 / 运行时异常 / 数值偏离 / 签名与超时 / 长度谷底与桩代码）各抽 10 题，共 **60 题**逐题精读题面、Label、学生代码与思维链，建立每题证据档案。
- 量化「`TRUE_STUDENT_CAPABILITY_GAP` vs `PROBLEM_OR_LABEL_NOISE` vs `JUDGE_FALSE_NEGATIVE` vs `SANDBOX_ENV_API_DRIFT`」，并将该 60 题作为**黄金标尺**用来标定 Stage 5 自动化快筛模型。

### Stage 5｜多模型关思考快筛毒题 + 跨模型防过筛捞回
严格按性价比分工：
1. **全量初筛主力（快模型关思考）**：`/v1/chat/completions` 传 `--thinking-mode thinking_disabled`（确认 `reasoning_tokens=0`），按纯度切出 **Tier 1（干净执行/编译/超时失败，纯度 82–87%）** 与 **Tier 2（干净逻辑/数值错）**。
2. **防过筛捞回（高准模型关思考）**：用 `--id-filter-json` 复扫初筛淘汰池，捞回漏杀真短板记为 **Tier 3**。
3. **小样本纯度抽审（Responses API `effort=none`）**：用 `--protocol responses --thinking-mode none` 对高风险子集抽审（300–400 题）核验分桶纯度。

```bash
# 1) 快速筛毒模型全量初筛
python3 skills/code-corpus-sft-refinery/scripts/screen_toxic_multimodel.py \
  --base-url "$SCREENER_A_URL" --model "$SCREENER_A_MODEL" --env-file "$SCREENER_A_ENV" \
  --thinking-mode thinking_disabled --prompt-version v2 \
  --wrong-jsonl "$WORK/final/wrong_cases.jsonl" \
  --out-jsonl "$WORK/toxic_screen/screener_a_all.jsonl" --workers 48

# 2) 跨模型复扫淘汰池捞回漏杀真短板
python3 skills/code-corpus-sft-refinery/scripts/screen_toxic_multimodel.py \
  --base-url "$SCREENER_B_URL" --model "$SCREENER_B_MODEL" --env-file "$SCREENER_B_ENV" \
  --thinking-mode thinking_disabled --prompt-version v2 \
  --wrong-jsonl "$WORK/final/wrong_cases.jsonl" \
  --id-filter-json "$WORK/toxic_screen/rejected_ids.json" \
  --out-jsonl "$WORK/toxic_screen/screener_b_rescan.jsonl" --workers 20 --max-retries 6
```

### Stage 6｜强教师高思考 SSE 蒸馏
- 默认高产出稳态配置：`reasoning_effort="high"`, `max_tokens=65536`, `temperature=1.0`, `top_p=0.95`, `stream=True + include_usage`。
- **零泄漏约束**：仅喂清洗后的 `problem_description`，**严禁喂原 `label.py` 或学生错解**；完整抓取 `reasoning_content` + `content` + `usage`。

```bash
python3 skills/code-corpus-sft-refinery/scripts/distill_teacher_sse.py \
  --input-jsonl "$WORK/toxic_screen/clean_tier1.jsonl" \
  --out-jsonl "$WORK/teacher_sft/tier1_rollouts.jsonl" \
  --base-url "$TEACHER_BASE_URL" --model "$TEACHER_MODEL" --env-file "$TEACHER_ENV" \
  --workers 32 --reasoning-effort high --max-tokens 65536 --temperature 1.0 --top-p 0.95 --strip-preamble
```

### Stage 7｜沙盒实跑 + 跨家族独立验收 + 卫生门控 + 真 Tokenizer 校验
- **严禁盲信原 `label.py` 验教师答案！** 必须先在隔离沙盒（`--sandbox-jobs 24`, `15s`）全量实跑，再对退出码 0 样本做跨家族独立题面一致性核验。
- **卫生门控与三分流**：拦截非 `stop`、stdout `NaN/Inf`、裸 `<think>` 标签与品牌词污染，导出：
  1. `train_openai_verified.jsonl`（干净可训 OpenAI `messages`，含 `reasoning_content` + `content`，物理剥离审计字段）；
  2. `brand_leak_recoverable.jsonl`（沙盒与跨家族均通过、仅因品牌词被拦，可随时重采回收）；
  3. `both_failed_for_analysis.jsonl`（学生与教师共错硬骨头，供下一轮根因拆解）。
- **真 Tokenizer 校验**：实跑目标学生本地 `AutoTokenizer` + `chat_template.jinja` 验证 `template_errors == 0`、`renders_think_block == True`（兼容 `transformers` v5 `BatchEncoding["input_ids"]`）。

```bash
python3 skills/code-corpus-sft-refinery/scripts/verify_and_export_sft.py \
  --problems-jsonl "$WORK/toxic_screen/clean_tier1.jsonl" \
  --rollouts-jsonl "$WORK/teacher_sft/tier1_rollouts.jsonl" \
  --exec-jsonl "$WORK/teacher_sft/tier1_exec.jsonl" \
  --out-dir "$WORK/teacher_sft/verified" \
  --verifier-base-url "$VERIFIER_BASE_URL" --verifier-model "$VERIFIER_MODEL" \
  --verifier-env "$VERIFIER_ENV" --workers 32 \
  --tokenizer-dir /path/to/student_model --strip-preamble
```
