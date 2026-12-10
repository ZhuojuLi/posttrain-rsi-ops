---
name: posttrain-closed-loop
description: >-
  Domain-agnostic automated post-training data closed loop for Thinking SFT, RLVR, and Stop-DPO across
  STEM, HLE, scientific coding, multimodal vision, and open-ended rubric tasks. Includes zero-FP
  matrix/import-aware and multimodal-block benchmark decontamination, multi-domain typed/CAS/atomic-rubric
  deterministic verification with <1% sibling-gold negative control, crash-safe flock/UUIDv5 competence
  routing (0/4 blind-teacher + Arm A v2 rescue, k=16 binomial MCQ chance filter, 0-overlap 50/50 SFT vs
  RLVR split, D2 diversity coreset sampling with Total Variation drift & SHA256 replay audit), a 4-layer
  stripped-scaffold zero-trace hygiene gate with sibling-rollout auto-swap and zero-cost Stop-DPO pair
  building, reasoning-conditioned zero-generation PPL anomaly pre-screening, a 3-axis multi-label
  cross-benchmark capability coordinate mapper (C1..C6 x Subject/Modality x M1..M4 with 0.0pp order-drift
  stability & 3-View focal-cell selection), safe ms-swift Thinking-SFT normalization & pre-flight auditing,
  4-source anti-homogeneity scaling (20:55:25 difficulty pyramid + +50pt gap calibration), and a zero-dependency
  16:9 widescreen pure-chart HTML conference report generator.
---

# Automated Post-Training Data Closed Loop（跨领域 Thinking SFT + RLVR 自动化数据闭环）

将多源原始题库（数理/生化/人文 HLE、多模态图表/医学影像、科研编程、开放采分点简答）通过**「1 条零重叠自动化主干 + 4 个可插拔领域适配器」**转化为经确定性校验、零评测污染、100% `uuid` 血缘可重放的 **Thinking SFT + RLVR (+ Stop-DPO)** 一体化交付包。

> **与兄弟 Skill 边界（职责正交、无缝串联）**：
> - **本 Skill（跨领域统一闭环主干与通用防雷工具箱）**：修补版防污染防火墙（豁免矩阵/import 误报 + 多模态块解析）、多领域确定性/CAS/原子 Rubric 校验与 `<1%` 负对照门禁、`Pass@k` 能力带零重叠分流（`0/4` 盲解清毒 + Arm A v2 抢救 + 4 层零痕迹门禁与零成本 `Stop-DPO`、`k=16` 选择题二项检验去猜中、`1–3/4` 哈希对半拆 SFT/RLVR）、D² 向量多样性核心集采样（`TV < 0.043` + SHA256 回放审计）及安全版 `ms-swift` Thinking-SFT 归一化预检。
> - 大规模存量**纯代码题库（10K–100K）**沙盒清洗、三模型关思考筛毒与代码双错抢救细则 → [code-corpus-sft-refinery](../code-corpus-sft-refinery/SKILL.md)
> - 1K–10K+ **新造自带可执行 `assert` 科学编程题**（XML 4 标签 + Stub 突变 + 离线 Docker 沙盒打包） → [exec-assert-code-synth](../exec-assert-code-synth/SKILL.md)
> - 公开基准 **75/25 物理盲测切池 + 失效骨架换载体造题** → [sft-gap-distill-loop](../sft-gap-distill-loop/SKILL.md)
> - 最终跨通道**监督 Token（SUP）混配账本**与多机训练稳态监控 → [base-preserving-sft-mix](../base-preserving-sft-mix/SKILL.md) / [swift-megatron-sft](../swift-megatron-sft/SKILL.md)
> - 通俗详解与预期收益全景指南 → [POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md](../../docs/POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md)

---

## 资产清单（全部零密钥、零硬编码路径、纯标准库开箱即用）

| 阶段 | 文件 | 作用 |
| :--- | :--- | :--- |
| 实证避坑与适配器 | [references/empirical-pitfalls-and-adapters.md](./references/empirical-pitfalls-and-adapters.md) | 5 大实测深坑定量复盘、4 大领域适配器、**双向模态思考预算纠偏**与**外网中断零自偏见内网降级 + `--phase gpu` 秒级清退协议** |
| 跨基准 3 轴元分类学 | [references/universal-7bucket-taxonomy-2026h2.md](./references/universal-7bucket-taxonomy-2026h2.md) | 2026 H2 **3 轴多标签能力坐标规范**（`C1..C6` 独立原子能力 × `Subject×Modality` × `M1..M4` 失效机制，消除单标签 ~30–50pp 顺序漂移，附 `581` 题 3-View 实证） |
| Stage 0 去污防火墙 | [scripts/decontaminate_v2.py](./scripts/decontaminate_v2.py) | 零依赖 `exact + 13-gram + 8-gram (>=0.55)` 防污染扫描；豁免低熵数字/矩阵与 Python `import` 模板（`5,479` SciCode 误报 `52 -> 0`），原生解析多模态 list `content` |
| Stage 0.5 零生成 PPL 排雷 | [scripts/ppl_anomaly_prescreen.py](./scripts/ppl_anomaly_prescreen.py) | `/v1/completions` 零生成 `prompt_logprobs` 边界对齐打分（默认 `--include-thinking`）+ 纯 `uuid` 关联 + `(turn_type × length_bucket)` 六宫格 Top 1% 异常选样（只排雷绝不一刀切误杀短答案） |
| Stage 2/3 类型化校验 | [scripts/typed_verifier.py](./scripts/typed_verifier.py) | 覆盖 `mcq / integer / numeric (2%\|3%轴量程\|5%读图) / numeric_expr / symbolic_cas / tuple / set / sequence / short_str / atomic_rubric`，内置 `--selftest` 与 `--neg-control` |
| Stage 2.5 跨基准 3 轴归因 | [scripts/universal_taxonomy_mapper.py](./scripts/universal_taxonomy_mapper.py) | 零依赖 **3 轴多标签归因器**（`C1..C6` 共现矩阵、`--check-order-stability` `<=5pp`、`--check-kappa` `>=0.65`、`--extract-defect-queue` + 3-View 焦点单元下钻） |
| Stage 3/4 分流与 D² 采样 | [scripts/partition_and_d2_curate.py](./scripts/partition_and_d2_curate.py) | `fcntl.flock` + 残尾 `truncate()` 自愈 + UUIDv5 血缘；`k=16` 选择题二项检验；`0/4` 盲审队列 vs `1–3/4` 50/50 零重叠 SFT/RLVR 切分（内置 4 层零痕迹检查）+ TF-IDF/Embedding **D² 多样性采样**与 `verify-replay` |
| Stage 3.5 零痕迹门禁 & Stop-DPO | [scripts/scaffold_hygiene_and_stop_dpo.py](./scripts/scaffold_hygiene_and_stop_dpo.py) | **4 层去脚手架零痕迹门禁（`audit-rescued`）**：题干未现词拦截、剥离规格 4-gram/归因反查、变体致谢拦截、`rtok>=500` 与开放 Rubric 核心名词锚定 + 同题兄弟轨迹自动替换；**零成本 `Stop-DPO` 配对（`build-stop-dpo`）** |
| Stage 5 Swift 归一化预检 | [scripts/swift_prep_and_audit.py](./scripts/swift_prep_and_audit.py) | 修复 2048 静默抹空 `<think>` 与 `KeyError: 'tools'`；默认 `max_thinking_tokens=65536`、`reasoning_effort="xhigh"`、Unicode `NFC`、`uuid` 保留、拦截裸短答 PPL 降权及 `train/val` 零 SHA256 重叠终检 |
| Stage 5.5 宽屏纯图表周报 | [scripts/render_widescreen_report.py](./scripts/render_widescreen_report.py) | 零依赖生成 `16:9` 横屏投影（`1420px / SVG viewBox 1240`）单列 5 图 HTML 汇报页（严格区分抽样外推差距与自造题放大差距），内置公网路径/IP/密钥零泄漏自检与 `--selftest` |
| 离线回归测试套件 | [tests/test_posttrain_closed_loop.py](../../tests/test_posttrain_closed_loop.py) | 覆盖全部实证深坑修复、负对照、二项检验、4 层去脚手架门禁、兄弟替换、`Stop-DPO`、D² `TV`、Swift 预检与宽屏图表渲染的单测 |

---

## 标准 6 步自动化闭环 SOP

> **硬前置纪律**：开跑前必读 [references/empirical-pitfalls-and-adapters.md](./references/empirical-pitfalls-and-adapters.md)。全程严守盲测隔离（**严禁**打开、打印或拼接任何锁死评测集原题）；任何新种子库入池前必须程序化全扫并精读 `>= 8` 条原始样本，绝不盲信表面 `verifier_passed` 或 `quality_score` 标签。

### Stage 0｜防污染防火墙 + 冻结零重叠本地代理验证集（`Proxy-Dev`）
1. 用 `decontaminate_v2.py` 对候选种子全量扫描全部目标评测集题干（同时覆盖纯文本与多模态 `[{"type":"text",...}]` 消息块，豁免纯矩阵与标准 `import` 头）：
   ```bash
   python3 skills/posttrain-closed-loop/scripts/decontaminate_v2.py \
     --candidate "$WORK/raw_candidates.jsonl" --bench-dir "$EVAL_STEMS_DIR" \
     --clean-out "$WORK/stage0_decontam.jsonl" --report "$WORK/stage0_decontam_report.json" --fail-on-hit
   ```
2. 按薄弱子域分层冻结 `Proxy-Dev`（写出 `proxy_dev.jsonl` 与 SHA256 清单），后续分流与打包一律传 `--exclude-prompts "$WORK/proxy_dev.jsonl"` 硬断言零重叠。

### Stage 0.5｜零生成 PPL 分桶异常选样排雷（可选预筛：只选样审计，绝不一刀切删短答案）
对存量无沙盒 SFT 语料或多轮工具轨迹，用 `ppl_anomaly_prescreen.py` 做零生成（`max_tokens=1, prompt_logprobs=0`）预筛，避开 `Spearman = -0.71` 短答案长度混淆与子集行号失配：
```bash
VLLM_API_KEY="$KEY" python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py score \
  --input "$WORK/sft_candidates.jsonl" --output "$WORK/ppl_scores.jsonl" \
  --base-url "http://127.0.0.1:8000/v1" --model student-thinking-model \
  --tokenizer-dir /path/to/local_fast_tokenizer --include-thinking

python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py select "$WORK/sft_subset.jsonl" "$WORK/ppl_scores.jsonl" \
  --percent 1 --out "$WORK/ppl_anomalies.jsonl" --report "$WORK/ppl_select_report.json"
python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py context "$WORK/sft_subset.jsonl" "$WORK/ppl_anomalies.jsonl" --offset 0 --limit 5
```

### Stage 1｜源风险分级、模态去捷径与三轨确定性 Verifier 负对照标定
1. **模态与题型去捷径**：多模态视觉题剥离图片跑 1 轮纯文本盲测剔除伪多模态题（`dropped_text_shortcut`）；计算/唯一实体类选择题剥离选项升维为开放简答。
2. **Verifier 正向自检与 `<1%` 负对照门禁**（所有 `gold` `100%` 自检通过，且同池换金标误放率 **`< 1.0%`**）：
   ```bash
   python3 skills/posttrain-closed-loop/scripts/typed_verifier.py --selftest --neg-control \
     --input "$WORK/stage1_filtered.jsonl" --max-false-accept 0.01 --out "$WORK/verifier_calibration.json"
   ```

### Stage 2｜官方解码口径 `Pass@4` 摸底（选择题补 `k=16` 去随机猜中）
- 严格对齐目标混合思考学生模型官方推理配置（`reasoning_effort="xhigh", temperature=1.0, top_p=0.95, top_k=20, max_tokens=49152`–`81920`），严禁用 `<=32K` 截断制造假死区；用 `typed_verifier.py --grade` 零噪声判分。

### Stage 2.5｜3 轴多标签跨基准能力坐标与焦点问题选取（`C1..C6 × Subject/Modality × M1..M4`）
跨领域统筹配比或汇报差距结构前，运行 `universal_taxonomy_mapper.py`（详见 [references/universal-7bucket-taxonomy-2026h2.md](./references/universal-7bucket-taxonomy-2026h2.md)），独立并行评估 6 大原子能力以彻底消除单标签瀑布流顺序敏感性（`arXiv:2611.13140`，实测 `0.00pp` vs `29.9pp`），自动隔离 `M4` 脏题并输出 **View 1（能力共现矩阵）+ View 2（跨基准 `L1×学科` 共振热力图）+ View 3（Top-ROI 焦点单元 L2 下钻配方）**：
```bash
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py \
  --spec "HLE-Sweep:hle:$WORK/stage2_passk_agg.jsonl" \
  --spec "Code-Eval:code:$WORK/graded_details.jsonl+$WORK/rollouts.jsonl" \
  --check-order-stability --extract-defect-queue "$WORK/m4_defect_quarantine.jsonl" \
  --out-jsonl "$WORK/taxonomy_3axis.jsonl" --out-json "$WORK/taxonomy_3view.json" --out-md "$WORK/taxonomy_3view.md"
```
- **Axis 1 (`C1..C6` 多标签)**：`C1_perception_and_grounding` ｜ `C2_domain_knowledge` ｜ `C3_formalization_and_decomposition` ｜ `C4_reasoning_and_quantitative_precision` ｜ `C5_executable_implementation` ｜ `C6_compliance_and_calibration`
- **Axis 2 (静态学科 × 模态)**：`Math | Physics_Materials | Chemistry_Biology | CS_Engineering | Humanities_Social_Business_Arts` × `text_only | single_image | multi_image_chart_formula | code_execution`
- **Axis 3 (`M1..M4` 失效机制)**：`M1_single_axis_deficit`（单能力靶向）｜ `M2_multi_capability_coordination`（多能力复合链合成）｜ `M3_reasoning_drift_overthinking`（最短轨迹压缩 + `Stop-DPO`）｜ `M4_benchmark_defect`（**物理隔离禁入合成**）

### Stage 3｜能力带分流、`0/4` Arm A v2 四层零痕迹抢救、`1–3/4` 零重叠 SFT/RLVR 与零成本 `Stop-DPO`
```bash
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py partition \
  --input "$WORK/stage2_passk_rollouts.jsonl" --exclude-prompts "$WORK/proxy_dev.jsonl" \
  --out-dir "$WORK/stage3_routed" --sft-share 0.50 --anchor-max-ratio 0.10 --alpha 0.10

python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py audit-rescued \
  --input "$WORK/rescued_0of4_candidates.jsonl" --specs-jsonl "$WORK/neutral_specs.jsonl" \
  --sibling-rollouts "$WORK/rescue_rollouts.jsonl" --clean-out "$WORK/sft_rescued_clean.jsonl" \
  --rejected-out "$WORK/sft_rescued_rejected.jsonl" --min-thinking-tokens 500 --report "$WORK/hygiene_audit.json"

python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py build-stop-dpo \
  --input "$WORK/stage2_passk_rollouts.jsonl" --output "$WORK/stop_dpo_pairs.jsonl" --report "$WORK/stop_dpo_report.json"
```
- **`0/4` 死区抢救与断网零自偏见降级**：强教师闭卷盲解清毒（若外网教师断连，严禁喂 `gold` 让学生自证，仅抢救预验真金标并将未验真 `0/4` 隔离至 `pending_blind_teacher_quarantine.jsonl`；`--phase gpu` 结束即刻清退专属卡核验 `0 MiB | FREE`）。提炼 3–5 条去粉红大象正向规格（多模态强制三段式 `Visual Evidence Inventory -> Domain Derivation -> Sanity Check`），闭卷采样并物理剥离规格后，过 **`audit-rescued` 四层零痕迹门禁**（自动替换至干净过关兄弟轨迹）。
- **`1–3/4` 边界高方差池 + `4/4` 锚点 + 零成本 `Stop-DPO`**：选择题过 `k=16` 二项检验（`p < 0.10`）；`1–3/4` 按 `uuid` SHA256 哈希 50/50 零重叠拆 SFT / RLVR；`4/4` 按 `<= 10%` SFT 主池经 D² 留锚点；同题既有紧凑过关轨迹又有 `finish_reason=="length"` 截断或 `>=2.0x` 冗长失败轨迹时，零额外算力自动配对导出 `stop_dpo_pairs.jsonl`。

### Stage 4｜D² 向量多样性核心集抽样、`TV < 0.043` 分布保真与 SHA256 回放锁死
```bash
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py d2-sample \
  --input "$WORK/sft_merged_candidates.jsonl" --out-dir "$WORK/stage4_curated" \
  --sample-ratio 0.20 --stratify-by domain --tv-attrs domain,difficulty,vtype --max-tv 0.043
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py verify-replay \
  --input "$WORK/sft_merged_candidates.jsonl" --manifest "$WORK/stage4_curated/replay_manifest.json"
```

### Stage 5｜安全版 `ms-swift` Thinking-SFT 归一化、预检审计与同目录一体化交付
1. 转换为 `ms-swift` 就绪格式（强制 `max_thinking_tokens=65536` 禁静默清空、安全默认 `tools="[]"`、`reasoning_effort="xhigh"`、Unicode `NFC`、保留 `uuid`、拦截裸短答 PPL 降权、硬校验 `train/val` 零 SHA256 重叠）：
   ```bash
   python3 skills/posttrain-closed-loop/scripts/swift_prep_and_audit.py prep \
     --input "$WORK/stage4_curated/selected_coreset.jsonl" --output "$DELIVERY/dataset_sft_ready.jsonl" \
     --reasoning-effort xhigh --max-thinking-tokens 65536 --overlong-policy error --report "$DELIVERY/sft_preflight_audit.json"
   ```
2. **单一扁平目录交付（`chmod -R a+rX`）**：同目录落盘 `dataset_sft*.jsonl`、`dataset_rlvr*.jsonl`、`proxy_dev*.jsonl`、1-to-1 `uuid` 对齐的 `verifiers.jsonl`、零外部依赖 `verifier.py`（带 `--selftest` 与 `--neg-control`）及注明完整思考窗口 `max_tokens`、单题 `--timeout` 与抽检证据的 `README.md`。
