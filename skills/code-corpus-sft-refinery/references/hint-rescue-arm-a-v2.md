# Dual-Failed Seed Rescue Reference · Arm A v2（中性科学规格 + 6 道硬门控）vs Arm B（Raw-Label）实证手册

本手册记录在科研编程 `249` 道双错硬骨头（目标 `student-thinking-model` 与 `strong-teacher-model` 均未闭卷做对）与 `85` 道第三方品牌词可回收池上的实测对照结论与避坑红线。

---

## 1. Step 0 毒 `label.py` 清洗铁律（绝不可跳过）

在双错超难题池上，**绝大部分失败并非模型不会，而是原参考 `label.py` 自身有 Bug 或与题面冲突**。
`249` 道双错题实测四分类结果：
- **`label_buggy_or_conflict`：`193 / 249`（77.5%）**（程序化规则剔除 `80` 道 + 跨模型核验标记 `113` 道）→ **强制隔离丢弃**，严禁拿去强洗 CoT；
- `missing_convention_underspecified`：`10 / 249`（4.0%）→ 移入题面补全池；
- `false_fail`：`2 / 249`（0.8%）→ 修脚本重跑；
- **`clean_rescue_seed`：`44 / 249`（17.7%）**（Step 2 复筛再隔离 `2` 道可疑 label，实际激活 **`42` 道**）。

---

## 2. Pilot 30 同题 A/B 与全量 42 题实证记分卡（统一 `Pass@4`）

| 评估维度 | 对照组 **Arm B**（Raw-Label 直接重写） | 实验组 **Arm A v1**（显式 Hint + 负向禁令） | 实验组 **Arm A v2**（同 30 题 · 去元提示中性规格） | 实验组 **Arm A v2**（全量 42 干净双错题） |
| :--- | :---: | :---: | :---: | :---: |
| **`wall_timeout` 超时样本** | `0/120` | `27/120`（高并发拥堵撞 420s） | **`0/120`**（20 并发 / 600s） | **`0/168`** |
| **题级跑通 / Oracle 等价率** | `100% / 100%` | `80% / 70%` | **`100% / 83.3%`** | **`100% / 85.7%`** |
| **盲审 + Oracle 双过率** | `20/30 (66.7%)` | `20/30 (66.7%)` | **`21/30 (70.0%)`** | **`30/42 (71.4%)`** |
| **机械/原文元泄密率** | 盲审 `42.9%`，原文 **`80%`** 复读 `reconstruct` | 盲审 `18.7%`，原文 **`80%`** 复读 `no mention hints` | 初检 **`13.1%`**，严筛后入库集 **`0%`** | 初检 **`15.0%`**，严筛后入库集 **`0%`** |
| **零泄密“纯洁”6 门控入库** | `9/30`（但 AST 高达 **`0.343`**） | `5/30 (16.7%)` | **`21/30 (70.0%)`**（**4.2×**） | **`30/42 (71.4%)`** |
| **入库 `<think>` 长度（基线 `17,677`）** | 均值 `416` / P50 `325`（**塌缩 -98%**） | 均值 `10,619` / P50 `11,696` | 均值 **`2,365`** / P50 **`1,311`**（-87%） | 均值 **`2,784`** / P50 **`1,417`**（**-84%**） |
| **归一化 AST 结构相似度** | **`0.2511`**（纯洁子集 **`0.343`**） | `0.0470`（`0` 克隆） | **`0.0670`**（`0` 克隆） | **`0.0641`**（`0` 克隆，比 Arm B 低 **4×–5.3×**） |
| **真实学生 Tokenizer 验收** | 淘汰 | 淘汰 | `template_errors=0` | `30/30`，总 `187,654` tok（P50 `4,807` / max `20,310`） |

---

## 3. 为什么 Arm B 必须淘汰、Arm A 必须升级到 v2

### 3.1 Arm B（Raw-Label）的三重致命毒害
1. **事后提纲式伪推导**：直接给模型看 `label.py` 并让其重写思维链，模型不再做真实数学/物理推导，而是把 `<think>` 塌缩成 250–380 token 的 5 行事后提纲（`-98%`）。
2. **高频元指令复读**：`14/20` 胜出样本开头直出 `"The user wants me to reconstruct a clean, complete, independent step-by-step reasoning process..."`。
3. **代码结构克隆与内部变量泄漏**：AST 结构相似度为 Arm A 的 **4×–5.3×**；即便未说 `reconstruct` 的样本，也会把 `label.py` 独有内部变量名（如 `current_slot_interaction_sum`、`effective_feature_count`）直接写进 `<think>`。

### 3.2 推理模型的“粉红大象（Pink Elephant）”效应与 Arm A v2 根治方案
- **踩坑根因（Arm A v1）**：在 Prompt 中显式写 `"You are given brief domain-guidance notes... NEVER mention hints... Think in 4 compact parts... Domain Formulation Notes (Internalize silently; NEVER mention these notes)"`，导致推理模型在长思考第一行把这些负向禁令当成任务约束直接复读（如 `"Need think in 4 compact parts. Need ensure no mention hints. The pitfall says..."`），令 `15/20` 条通过 Oracle 的样本被元泄密污染。
- **v2 根治四件套**：
  1. **System Prompt 100% 对齐生产 SFT**，彻底删除任何提及 hint/note/pitfall/4 parts/never mention/reconstruct 的元指令；
  2. **Step 2 中性声明式重写**：用无思考清洗器把科学诊断要点改写成 3–5 条纯正向声明式技术规格（正则硬拦截 `hint|note|guidance|pitfall|avoid|warning|mistake|error|wrong|instead of|never mention|4 parts|reconstruct|reference|label` 以及 `label.py` 独有标识符与代码块），无缝附于题面后；**入库导出时物理剥离该补充段，只保留原题 `problem_description`**；
  3. **混合推理强度 `Pass@4`（`2×low + 2×medium`, `T=[0.4, 0.6, 0.4, 0.6]`, `workers=20`, `wall_timeout=600s`）**：实测 `28/32` 胜出样本由 `low` 档产出，既避免长思考胡乱元反思，又保留 `medium` 档兜底高难推导；
  4. **6 道硬门控 + 二次细微词严查**：必须同时过 ① 沙盒执行（`rc==0` 且无 `NaN/Inf`）、② 禁网/禁子进程、③ Alpha 归一化 `ast.unparse()` 行级非克隆（`>15` 行且 `>0.85` 拦截）、④ 扩展机械元泄密/细微规格词（含 `technical spec`）/品牌词零命中、⑤ 跨家族独立盲审（**剥离补充规格与 `label.py`，检查 `<think>` 头 12K + 尾 6K**）、⑥ **Oracle `label.py` 等价性验证**（防止单靠无 label 盲审放过如 RMSF 分母 `N` vs `N-1` 等细微约定偏差）。

---

## 4. 品牌词污染池（`brand_leak_recoverable.jsonl`）零 Hint 快速回收规程

- 凡沙盒与跨家族验题已通过、仅因教师模型在 `reasoning_content` 中偶发品牌词（如 `"As ChatGPT..."`，约 `5.4%`）被拦截的题目，**无需给 Hint**！
- 直接调用 `scripts/rescue_step3_generate_v2.py --mode brand-resample`（干净原题、`Pass@3` 遇品牌词自动重试）→ 隔离沙盒 → **与原主库完全同口径的题面跨家族验题器**（注意：不可对未过 Step 0 审计的普通合成题强行用严苛 `label.py` 逐字对账，否则会误杀遵循题面显式公式但原 `label.py` 含未写明约定的正确解）。
- 实测：`85` 题闭卷去污重采 **`83/85`（97.6%）** 沙盒通过且零品牌词，同口径跨家族验收净回收 **`+69` 条**（总主库 `1,232 + 69 + 30 = 1,331` 条，真实学生 Tokenizer `template_errors=0`，`20.98M` tokens）。
