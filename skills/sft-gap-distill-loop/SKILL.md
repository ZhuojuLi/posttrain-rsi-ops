---
name: sft-gap-distill-loop
description: 跨领域通用的“差距诊断驱动 + 75/25 物理盲测隔离 + 失效骨架换载体合成 + ZPD 自适应蒸馏 + 五重硬核质检 + 盲测 A/B 放行”六步 SFT 数据生产闭环与自动流工具。适用于红蓝对抗、垂类定向提分、多模态/科研代码/金融/医疗/法律/GUI/Agent 等任意新领域的精准增量 SFT 造数与验收。
---

# SFT 差距驱动蒸馏闭环（跨领域通用 Skill + 自动流工具）

本 Skill 沉淀了一套**领域无关（Domain-Agnostic）的 6 步 SFT 数据制备与验证闭环**。核心原则是：**把公开/参考基准当「75% 病历库 + 25% 本地模拟盲测尺」，绝不盲目造通用数据，也绝不拿原题或浅改写去训；一切新领域迁移只需替换一份 `domain.yaml` 和 ~80 行 `SeedAdapter + VerifierAdapter` 插件，其余 6 步全部复用。**

### 与兄弟 Skill 的职责边界（不重叠、无缝串联）
- **本 Skill（上游精准造数闭环）**：切池锁盲测 → 双模型摸底抓 `B01/B10` → 抽失效骨架换载体合成与蒸馏 → 单包五重质检导出 → 25% 盲测池 A/B 放行判定。
- 从已有大规模噪声代码题库（10K–100K 条）做沙盒清洗、多模型筛毒与蒸馏 → [code-corpus-sft-refinery](../code-corpus-sft-refinery/SKILL.md)
- 按需启停专属 vLLM 推理服务做大规模学生筛选/评测 → 参见 `rsi/eval_runner.py` 或自备 OpenAI 兼容服务端点
- 与基座通用回放数据按监督 token 混合建库 → [base-preserving-sft-mix](../base-preserving-sft-mix/SKILL.md)
- 训练前跨家族语义抽审 → 使用本 Skill 内置 `workflows/gap_distill_workflow.py`（或配合 `rsi/data_qa_harness.py`）
- 多机 Megatron-SWIFT SFT 训练执行 → [swift-megatron-sft](../swift-megatron-sft/SKILL.md)
- 训后盲测与防退化复测 → 使用本 Skill 第 6 步 `blind-verify` + 冻结回归集

---

## 资产清单（全部开箱即用）

| 组件 | 路径 | 作用 |
|---|---|---|
| **统一 6 步 CLI** | [scripts/gap_loop_cli.py](scripts/gap_loop_cli.py) | `split` / `probe` / `diagnose` / `synthesize` / `audit` / `blind-verify` 全自动执行 |
| **直连容错网关** | [scripts/llm_gateway.py](scripts/llm_gateway.py) | 零代理直连、磁盘断点缓存、429 指数退避、慢超时最多 1 次重试防卡死、硬预算熔断 |
| **新领域插件基类** | [scripts/plugin_base.py](scripts/plugin_base.py) | `SeedTask` / `SeedAdapter` / `VerifierAdapter` 最小契约 |
| **新领域配置模板** | [templates/domain_pack_template.yaml](templates/domain_pack_template.yaml) | 接入新领域（学生/老师/中立裁判端点、模板约束、预算配额） |
| **造数配方模板** | [templates/recipe_template.yaml](templates/recipe_template.yaml) | Stage 3 产出、人工拍板后驱动 Stage 4 的失效骨架配方 |
| **插件接入样板** | [templates/verifier_plugin_template.py](templates/verifier_plugin_template.py) | ~60 行新领域自定义种子与硬校验器模板 |
| **Antigravity 自动流** | [workflows/gap_distill_workflow.py](workflows/gap_distill_workflow.py) | 适配 `run_workflow` 的多赛道并行失效骨架分析 + 盲审工作流 |
| **10 条血泪避坑红线** | [references/pitfalls-and-gates.md](references/pitfalls-and-gates.md) | 实战踩出来的 10 条硬门控（含品牌泄漏、思考裁判长度、超时风暴等） |
| **三赛道参考配置** | [references/example-3track-domain.yaml](references/example-3track-domain.yaml) | 三赛道多模型端点与预算配置样板 |
| **端到端离线单测** | [tests/test_gap_loop_cli.py](tests/test_gap_loop_cli.py) | 零 API 费用验证全部 6 个阶段的隔离、去污、过滤与放行逻辑 |

---

## 标准 6 步执行 SOP

> **硬前置纪律**：执行前必读 [references/pitfalls-and-gates.md](references/pitfalls-and-gates.md)。所有步骤均遵循**预算先控、证据先行、人工拍板配方后再批量烧老师 API**。

### Stage 1｜物理硬切池：`75% 驱动池` vs `25% 锁死盲测池`
```bash
python3 scripts/gap_loop_cli.py split \
  --inputs bench_a.jsonl bench_b.jsonl \
  --out-dir ./eval_pools \
  --stratum-key subject --drive-ratio 0.75 --seed 20261207
```
- **硬门控**：自动按学科/任务族分层切分，硬断言零 ID 交集，输出 `split_manifest.json`，并对 `local_holdout_25/` 递归执行 **`chmod a-w`** 物理锁死。此后严禁将 `local_holdout_25/` 暴露给任何错例分析或造数 Prompt。

### Stage 2｜Drive-75% 双模型摸底（官方解码口径核对 + 预算熔断 + 断点续跑）
- **前置硬检查**：开跑前**必须先读目标学生模型本地目录的 `generation_config.json` + `README.md`（Best Practices / Sampling / Output Length）+ `chat_template.jinja`**，严格按官方推荐采样参数（如 `student-thinking-model` Thinking Mode：`temperature=1.0, top_p=0.95, top_k=20, max_tokens=81920`）跑主基线，严禁凭惯例硬编码 `temp=0.6 / 16K-32K` 制造假性截断！
```bash
# Student 与 Teacher 在同一批 dev_drive_75 切片上跑（短答强制挂跨家族中立裁判）
python3 scripts/gap_loop_cli.py probe \
  --config domain.yaml --endpoint student \
  --input ./eval_pools/dev_drive_75/bench_a_drive.jsonl \
  --output ./runs/diag/student_bench_a.jsonl --summary ./runs/diag/student_bench_a.summary.json \
  --judge-endpoint neutral_judge --concurrency 16 --max-tokens 81920 --temperature 1.0 --top-p 0.95 --top-k 20 --timeout 600 --budget-usd 0

python3 scripts/gap_loop_cli.py probe \
  --config domain.yaml --endpoint teacher \
  --input ./eval_pools/dev_drive_75/bench_a_drive.jsonl \
  --output ./runs/diag/teacher_bench_a.jsonl --summary ./runs/diag/teacher_bench_a.summary.json \
  --judge-endpoint neutral_judge --concurrency 24 --max-tokens 16384 --timeout 240 --budget-usd 10.0
```
- **避坑**：若需复用同事已跑好的学生基线，确保切池 ID 1-to-1 对齐，不重复烧卡；短答裁判必须跨家族且 `max_tokens >= 2048`（已内置）。

### Stage 3｜四象限 `B01/B10` 归因与失效骨架配方生成（人工审批卡点）
```bash
python3 scripts/gap_loop_cli.py diagnose \
  --drive-input ./eval_pools/dev_drive_75/bench_a_drive.jsonl \
  --student-jsonl ./runs/diag/student_bench_a.jsonl \
  --teacher-jsonl ./runs/diag/teacher_bench_a.jsonl \
  --holdout-dir ./eval_pools/local_holdout_25 \
  --student-keep first --target-samples 2500 --self-replay-ratio 0.08 \
  --out-json ./runs/diag/b01_b10_bench_a.json
```
- **核心判读**：
  - **`B01`（Teacher✓ Student✗）**：拆出 **`truncation_overthinking`（截断/过度反思）** vs **`capability_gap`（真能力硬伤）**。若截断占比 `>= 45%`，自动将全局筛选策略设为 `shortest_clean`（专治长链死循环）。
  - **`B10`（Student✓ Teacher✗）**：记录优势区，映射为 8–10% `self_replay` 保底配额。
- **多赛道编排**：可调用 `run_workflow(ScriptPath=".../workflows/gap_distill_workflow.py", ...)` 并行扇出各赛道失效骨架抽取，合成 `recipe.yaml` 后**必须由人确认**再进 Stage 4。

### Stage 4｜失效骨架换载体合成 + ZPD 筛选 + 自适应蒸馏
```bash
python3 scripts/gap_loop_cli.py synthesize \
  --config domain.yaml --recipe ./runs/recipe_approved.yaml \
  --plugin ./my_domain_plugin.py --out-dir ./runs/sft_v1 \
  --student-k 4 --teacher-max-n 4 --student-concurrency 16 --teacher-concurrency 24 \
  --budget-usd 40.0
```
- **核心机制**：
  - 80%+ 种子由 `SeedAdapter` 从外部干净语料/程序化引擎按失效骨架新造（严禁抄原题或换数浅改写）；
  - 学生先跑 `k` 轮：全对（`k/k`）直接跳过不花老师钱，仅按 `self_replay_rate` 保留最简洁学生原生正确轨迹；
  - 其余进入老师 **`N=2` 快停 → 失败补至 `N=4`** 自适应蒸馏，每条均过 `VerifierAdapter` Ground-Truth 硬校验。

### Stage 5｜五重硬核质检 + 物理脱敏导出
```bash
python3 scripts/gap_loop_cli.py audit \
  --audit-jsonl ./runs/sft_v1/audit_raw.jsonl \
  --export-dir ./runs/sft_v1/export \
  --decontam-dirs ./eval_pools/local_holdout_25 ./eval_pools/dev_drive_75 \
  --tokenizer-dir /path/to/student_model --reasoning-effort xhigh --max-seq-len 16384
```
- **五道硬门控**：① 双向 13-gram 去污（同时拦 25% 盲测池 + 75% 驱动池原题浅改写）+ 官方 Canary 拦截；② 第三人称/全称品牌自称、工具/Traceback、参考答案窥视、循环反思、`<think>` 标签外泄拦截；③ 跨家族 LLM 抽检（见 `workflows/gap_distill_workflow.py`）；④ 目标学生真 Tokenizer + Jinja 模板零报错校验；⑤ `train_openai.jsonl` 物理剥离所有内部审计与 GT 字段。

### Stage 6｜训练回归后：25% 本地锁死盲测池 A/B 验收
```bash
python3 scripts/gap_loop_cli.py blind-verify \
  --pre-sft-jsonl ./runs/blind/pre_sft_holdout25.jsonl \
  --post-sft-jsonl ./runs/blind/post_sft_holdout25.jsonl \
  --min-gain-pct 1.0 --max-regression-ratio 0.05 \
  --out-json ./runs/blind/release_verdict.json
```
- 只输出聚合净增益、截断率降幅、`0→1` / `1→0` 翻转数与 `SHIP` / `HOLD_OR_ROLLBACK` 结论，全程零题干暴露；过关后再叠加通用防退化回归集验收即可上场。

---

## 迁移到全新领域的 3 步清单（< 30 分钟接入）
1. 复制 [templates/domain_pack_template.yaml](templates/domain_pack_template.yaml)，填入新领域的 Student / Teacher / 跨家族 Judge 端点与目标学生 Tokenizer 路径；
2. 准备该领域的参考评测 JSONL（每行含 `id`, `subject`, `question_type`, `prompt`, `answer`，多模态可选 `images`, `vision_only`），先跑 Stage 1–3 拿到 `B01/B10` 诊断；
3. 复制 [templates/verifier_plugin_template.py](templates/verifier_plugin_template.py)，实现新领域的 `SeedAdapter`（外部干净题源/程序化生成）与 `VerifierAdapter`（单测/符号/规则/视觉门控），直接跑 Stage 4–6 闭环。
