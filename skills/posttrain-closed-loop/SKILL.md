---
name: posttrain-closed-loop
description: >-
  Domain-agnostic automated post-training data closed loop for Thinking SFT and RLVR across STEM, HLE,
  scientific coding, multimodal vision, and open-ended rubric tasks. Includes zero-FP matrix/import-aware
  and multimodal-block benchmark decontamination, multi-domain typed/CAS/atomic-rubric deterministic
  verification with <1% sibling-gold negative control, crash-safe flock/UUIDv5 competence routing (0/4
  blind-teacher + Arm A v2 rescue, k=16 binomial MCQ chance filter, 0-overlap 50/50 SFT vs RLVR split,
  D2 diversity coreset sampling with Total Variation drift & SHA256 replay audit), reasoning-conditioned
  zero-generation PPL anomaly pre-screening stratified by turn type and token-length buckets, and safe
  ms-swift Thinking-SFT normalization & pre-flight auditing.
---

# Automated Post-Training Data Closed Loop（跨领域 Thinking SFT + RLVR 自动化数据闭环）

将多源原始题库（数理/生化/人文高难推理、多模态图表/医学影像、科研编程、开放采分点简答）通过**「1 条零重叠自动化主干 + 4 个可插拔领域适配器」**转化为经确定性校验、零评测污染、100% `uuid` 血缘可重放的 **Thinking SFT + RLVR** 一体化交付包。

> **与兄弟 Skill 边界（职责正交、无缝串联）**：
> - **本 Skill（跨领域统一闭环主干与通用防雷工具箱）**：修补版防污染防火墙（豁免矩阵/import 误报 + 多模态块解析）、零生成带思考上下文 PPL 二维分桶异常排雷、多领域确定性/CAS/原子 Rubric 校验与 `<1%` 负对照门禁、`Pass@k` 能力带零重叠分流（`0/4` 盲解清毒 + Arm A v2 抢救、`k=16` 选择题二项检验去猜中、`1–3/4` 哈希对半拆 SFT/RLVR）、D² 向量多样性核心集采样（`TV < 0.043` + SHA256 回放审计）及安全版 `ms-swift` Thinking-SFT 归一化预检。
> - 大规模存量**纯代码题库（10K–100K）**沙盒清洗、多模型关思考筛毒与代码双错抢救细则 → [code-corpus-sft-refinery](../code-corpus-sft-refinery/SKILL.md)
> - 1K–10K+ **新造自带可执行 `assert` 科学编程题**（XML 4 标签 + Stub 突变 + 模块隔离 Verifier 交付） → [exec-assert-code-synth](../exec-assert-code-synth/SKILL.md)
> - 公开基准 **75/25 物理盲测切池 + 失效骨架换载体造题** → [sft-gap-distill-loop](../sft-gap-distill-loop/SKILL.md)
> - 最终跨通道**监督 Token（SUP）混配账本**与多机训练稳态监控 → [base-preserving-sft-mix](../base-preserving-sft-mix/SKILL.md) / [swift-megatron-sft](../swift-megatron-sft/SKILL.md)
> - 通俗详解与预期收益全景指南 → [POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md](../../docs/POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md)

---

## 资产清单（全部零密钥、零硬编码路径、纯标准库开箱即用）

| 阶段 | 文件 | 作用 |
| :--- | :--- | :--- |
| 实证避坑与适配器 | [references/empirical-pitfalls-and-adapters.md](references/empirical-pitfalls-and-adapters.md) | 5 大实测致命深坑定量复盘（2048 静默清空 `<think>`、裸短答 PPL 误杀 95%、矩阵 13-gram 误报、脏金标 76% 自偏见、多模态 12.4K 欠思考）与 4 大领域适配器规范 |
| Stage 0 去污防火墙 | [scripts/decontaminate_v2.py](scripts/decontaminate_v2.py) | 零依赖 `exact + 13-gram + 8-gram (>=0.55)` 防污染扫描；豁免低熵数字/矩阵与 Python `import` 模板（`5,479` 科研代码题误报 `52 -> 0`），原生解析多模态 list `content` |
| Stage 0.5 零生成 PPL 排雷 | [scripts/ppl_anomaly_prescreen.py](scripts/ppl_anomaly_prescreen.py) | `/v1/completions` 零生成 `prompt_logprobs` 边界对齐打分（默认 `--include-thinking` 带思考上下文）+ 纯 `uuid` 关联 + **`(turn_type × length_bucket)` 二维分桶** Top 1% 异常选样与分页原文复查（`ok \| issue \| uncertain`，只排雷绝不一刀切误杀短答案） |
| Stage 2/3 类型化校验 | [scripts/typed_verifier.py](scripts/typed_verifier.py) | 覆盖 `mcq / integer / numeric (2%|3%轴量程|5%读图) / numeric_expr / symbolic_cas (SymPy+AST多点) / tuple / set / sequence / short_str (否定词保护) / atomic_rubric`，内置 `--selftest` 与 `--neg-control` 同池换金标负对照审计 |
| Stage 3/4 分流与 D² 采样 | [scripts/partition_and_d2_curate.py](scripts/partition_and_d2_curate.py) | `fcntl.flock` + 残尾 `truncate()` 崩溃自愈 + UUIDv5 血缘；`k=16` 选择题二项分布去随机猜中；`0/4` 盲审抢救队列 vs `1–3/4` 50/50 零重叠 SFT/RLVR 切分（含 `META_LEAK_RE` 与思答一致性检查）+ TF-IDF/Embedding **D² 多样性采样**、`TV` 漂移报告与 `verify-replay` |
| Stage 5 Swift 归一化预检 | [scripts/swift_prep_and_audit.py](scripts/swift_prep_and_audit.py) | 修复 2048 静默抹空 `<think>` 与 `KeyError: 'tools'`；默认 `max_thinking_tokens=65536`、`reasoning_effort="xhigh"`、Unicode `NFC` 归一化、`uuid` 保留、拦截裸短答 PPL 降权及 `train/val` 零 SHA256 重叠终检 |
| 离线回归测试套件 | [tests/test_posttrain_closed_loop.py](../../tests/test_posttrain_closed_loop.py) | 覆盖全部 5 类实证 Bug 修复、二维分桶 PPL 排雷、负对照、二项检验、零重叠、D² `TV` 与 Swift 预检的零成本单测 |

---

## 标准 6 步自动化闭环 SOP

> **硬前置纪律**：开跑前必读 [references/empirical-pitfalls-and-adapters.md](references/empirical-pitfalls-and-adapters.md)。全程严守盲测隔离（**严禁**打开、打印或拼接任何锁死评测集原题）；任何新种子库入池前必须程序化全扫并精读 `>= 8` 条原始样本，绝不盲信表面 `verifier_passed` 或 `quality_score` 标签。

### Stage 0｜防污染防火墙 + 冻结零重叠本地代理验证集（`Proxy-Dev`）
1. 用 `decontaminate_v2.py` 对候选种子全量扫描全部目标评测集题干（同时覆盖纯文本与多模态 `[{"type":"text",...}]` 消息块，豁免纯矩阵与标准 `import` 头）：
   ```bash
   python3 skills/posttrain-closed-loop/scripts/decontaminate_v2.py \
     --candidate "$WORK/raw_candidates.jsonl" \
     --bench-dir "$EVAL_STEMS_DIR" \
     --clean-out "$WORK/stage0_decontam.jsonl" \
     --report "$WORK/stage0_decontam_report.json" --fail-on-hit
   ```
2. 按薄弱子域分层冻结 `Proxy-Dev`（写出 `proxy_dev.jsonl` 与 SHA256 清单），后续分流与打包一律传 `--exclude-prompts "$WORK/proxy_dev.jsonl"` 硬断言零重叠。

### Stage 0.5｜沙盒静态预筛 + 零生成 PPL 分桶异常选样排雷（只选样审计，绝不一刀切删短答案）
- **有沙盒/单测的代码题**：优先走 [validate_code_corpus.py](../code-corpus-sft-refinery/scripts/validate_code_corpus.py) 或 [verifier_template.py](../exec-assert-code-synth/scripts/verifier_template.py) 做确定性执行预筛。
- **存量无沙盒 SFT 语料或多轮工具轨迹**：使用 `ppl_anomaly_prescreen.py` 做极低成本零生成（`max_tokens=1, prompt_logprobs=0`）预筛，同时避开 `Spearman = -0.71` 短答案长度混淆与子集行号失配两大深坑：
  1. **带思考上下文 + 字符偏移对齐打分（`score`）**：默认 `--include-thinking`（让最终答案条件化于 `<think>...</think>` 之上而非裸答冷算），联合分词并用 `offset_mapping` 精确锁死答案 token 边界，支持 `fcntl.flock` 与 SHA256 断点续跑：
     ```bash
     VLLM_API_KEY="$KEY" python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py score \
       --input "$WORK/sft_candidates.jsonl" --output "$WORK/ppl_scores.jsonl" \
       --base-url "http://127.0.0.1:8000/v1" --model student-thinking-model \
       --tokenizer-dir /path/to/local_fast_tokenizer --include-thinking
     ```
  2. **纯 `uuid` 关联 + `turn_type × length_bucket` 二维分桶选样（`select` & `context`）**：按 `tool_call / assistant_text` × `short_<=16tok / medium_17_256tok / long_>256tok` 六宫格独立取每桶 Top `--percent 1`（或 `--top N`）高 `log_ppl` 异常候选，再分页调取完整上下文输出有原文证据的 `ok | issue | uncertain` 判定（**严禁**凭原始 PPL 阈值自动删题或降权短 `\boxed{}` 答案）：
     ```bash
     python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py select \
       "$WORK/sft_subset.jsonl" "$WORK/ppl_scores.jsonl" \
       --percent 1 --out "$WORK/ppl_anomalies.jsonl" --report "$WORK/ppl_select_report.json"

     python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py context \
       "$WORK/sft_subset.jsonl" "$WORK/ppl_anomalies.jsonl" --offset 0 --limit 5
     ```

### Stage 1｜源风险分级、模态去捷径与三轨确定性 Verifier 负对照标定
1. **模态与题型去捷径**：
   - 多模态视觉题：剥离图片跑 1 轮纯文本盲测，剔除不看图即可答对的伪多模态题（`dropped_text_shortcut`）及 `unanswerable` 题；
   - 计算/唯一实体类选择题：剥离选项升维为开放简答题，消除排除法捷径。
2. **Verifier 正向自检与 `<1%` 负对照门禁**：
   ```bash
   python3 skills/posttrain-closed-loop/scripts/typed_verifier.py --selftest --neg-control \
     --input "$WORK/stage1_filtered.jsonl" \
     --max-false-accept 0.01 --out "$WORK/verifier_calibration.json"
   ```
   - 所有入池题目的 `gold` 必须 `100%` 通过自身 Verifier，且同池换金标误放率 **`< 1.0%`**；无法可靠规则/CAS/原子 Rubric 判分的自由长文本一律禁入 RLVR。

### Stage 2｜官方解码口径 `Pass@4` 摸底（选择题补 `k=16` 去随机猜中）
- 严格对齐目标 `student-thinking-model` 官方推理配置（如 Thinking Mode：`temperature=1.0, top_p=0.95, top_k=20, max_tokens=65536`–`81920`），严禁用 `32K` 截断制造假盲区。
- 用 `typed_verifier.py --grade` 对所有采样轨迹做零裁判噪声判分。

### Stage 3｜能力带自动分流、`0/4` 盲审 Arm A v2 抢救与 `1–3/4` 零重叠 SFT/RLVR 切分
```bash
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py partition \
  --input "$WORK/stage2_passk_rollouts.jsonl" \
  --exclude-prompts "$WORK/proxy_dev.jsonl" \
  --out-dir "$WORK/stage3_routed" \
  --sft-share 0.50 --anchor-max-ratio 0.10 --alpha 0.10
```
- **`0/4` 死区队列（`blind_teacher_audit_and_arm_a_v2_queue.jsonl`）**：
  1. **强教师闭卷盲解验真**：不喂 `gold`，剔除约 `~33%` 错标/歧义脏题；
  2. **去粉红大象中性科学规格（`Arm A v2`）**：严禁喂参考答案重写（`Arm B`），仅提炼 3–5 条零答案、零魔法数字、零禁词（禁 `hint/reference/gold/must not mention`）的正向科学原理或**视觉读图区域清单**；
  3. **学生闭卷 `Pass@4` 生成 + 物理剥离规格**：多模态题强制 `<think>` 首段先做结构化视觉证据转录（治 `12.4K` 欠思考断崖）；入库时将临时规格彻底剥离，仅留通过 `typed_verifier` + `META_LEAK_RE` + 独立盲审一致性检查的最短轨迹并入 SFT。
- **`1–3/4` 边界高方差池**：选择题先过 `k=16` 精确二项检验（`p < 0.10`），剔除猜中题；其余按 **`uuid` SHA256 哈希 50/50 严格零重叠切分**——SFT 半池取最短自洽无泄密原生正确轨迹，RLVR 半池直接生成高奖励方差 `rlvr_pool.jsonl`。
- **`4/4` 简单题**：按 `<= 10%` SFT 主池上限经 **D² 多样性采样**留作反钟摆防遗忘锚点，其余丢弃。

### Stage 4｜D² 向量多样性核心集抽样、`TV < 0.043` 分布保真与 SHA256 回放锁死
对大规模候选池或混配子集做精筛扩量时，用分层 D² 采样替代拍脑袋随机抽样，并校验 `100%` 可重放：
```bash
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py d2-sample \
  --input "$WORK/sft_merged_candidates.jsonl" \
  --out-dir "$WORK/stage4_curated" \
  --sample-ratio 0.20 --stratify-by domain \
  --tv-attrs domain,difficulty,vtype --max-tv 0.043

python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py verify-replay \
  --input "$WORK/sft_merged_candidates.jsonl" \
  --manifest "$WORK/stage4_curated/replay_manifest.json"
```

### Stage 5｜安全版 `ms-swift` Thinking-SFT 归一化、预检审计与同目录一体化交付
1. 转换为 `ms-swift` 就绪格式（强制 `max_thinking_tokens=65536` 禁静默清空、安全默认 `tools="[]"`、注入 `reasoning_effort="xhigh"`、Unicode `NFC` 归一化、保留 `uuid`、拦截裸短答 PPL 降权、硬校验 `train/val` 零 SHA256 重叠）：
   ```bash
   python3 skills/posttrain-closed-loop/scripts/swift_prep_and_audit.py prep \
     --input "$WORK/stage4_curated/selected_coreset.jsonl" \
     --output "$DELIVERY/dataset_sft_ready.jsonl" \
     --reasoning-effort xhigh --max-thinking-tokens 65536 \
     --overlong-policy error --report "$DELIVERY/sft_preflight_audit.json"
   ```
   *（可选传入 `--tokenizer-dir /path/to/student_tokenizer` 执行精确 BPE 长度与 `chat_template` `<think>` 闭合实测；进 `ms-swift` 容器后再核验 token 级 `loss_scale` 连续区间。）*
2. **单一扁平目录交付（`chmod -R a+rX`）**：将 `dataset_sft*.jsonl`、`dataset_rlvr*.jsonl`、`proxy_dev*.jsonl`、1-to-1 `uuid` 对齐的 `verifiers.jsonl`、独立可执行的 `verifier.py`（带 `--selftest` 与 `--neg-control`）及注明漏斗计数与原题抽检证据的 `README.md` 置于同一交付目录。
