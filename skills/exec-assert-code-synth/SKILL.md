---
name: exec-assert-code-synth
description: >-
  End-to-end scalable synthetic scientific-coding SFT & RLVR data engine generating 1K-10K+ problems with
  executable Python assert verifiers across 4 heterogeneous sources (External Public STEM, 17-Library
  Repo-Grounded with <=35/topic cap, Stock Long-Tail assert-upgrade, and 18%-20% Proven 4/4 fast-clean
  on-policy student replay), [MULTI_ASSERT_DIAG] collect-all-asserts 2-round self-repair (66.8%-69.9% yield),
  AST Stub + numeric-perturbation gating, 13-gram + Embedding/AST anti-homogeneity dedup, dual-teacher
  closed-book distillation, official 65K ZPD calibration (Qwen3.8-Next 34.5% vs Kimi-3.1 85.0% / DeepSeek 87.0%,
  +52.5pt gap), and single-directory Dataset + uuid-aligned verifier.py delivery.
---

# Executable-Assert Code Synthesis & Verifier Delivery（10K+ 水平扩量造数 + 同目录 Verifier 交付）

将已验证的高质量科研编程种子与 30 个真实科学计算库 API 专题，转化为**自带可执行 `assert` 单测（零 LLM 裁判噪声）的大规模 Thinking SFT / RLVR 题库**，并打通存量深挖、`5:1` 监督 Token 混配与同目录 `Dataset + verifiers.jsonl + verifier.py` 一体化交付。

> **与兄弟 Skill 边界（无缝串联、零重叠）**：
> - **清洗精炼已有原始代码题库（10K–100K 条）+ 双错 Arm A v2 抢救** → [code-corpus-sft-refinery](../code-corpus-sft-refinery/SKILL.md)
> - **本 Skill**：从验证种子与 30 个科学计算库 API 专题**新造自带可执行 `assert` 单测的难题（1K–10K+）**、存量 `Pass@4`/毒 `label.py` 深挖、64K/65K 四象限 ZPD 定标、5:1 混配与同目录模块隔离 Verifier 交付。
> - **跨领域/多模态自动化数据闭环总控（防污染防火墙、多题型/CAS/原子 Rubric 校验 + `<1%` 负对照、`Pass@k` 零重叠 SFT/RLVR 路由、D² 多样性核心集与安全版 Swift 预检）** → [posttrain-closed-loop](../posttrain-closed-loop/SKILL.md)
> - 从通用 Benchmark 抽失效骨架造题 + 75/25 盲测放行 → [sft-gap-distill-loop](../sft-gap-distill-loop/SKILL.md)
> - 监督 Token 混配与多机 Megatron-SWIFT 训练 → [base-preserving-sft-mix](../base-preserving-sft-mix/SKILL.md) / [swift-megatron-sft](../swift-megatron-sft/SKILL.md)

---

## 资产清单（全部参数化、零密钥、纯标准库开箱即用）

| 模块 | 文件 | 作用 |
|---|---|---|
| 实证基准与避坑 | [references/benchmarks-and-pitfalls.md](references/benchmarks-and-pitfalls.md) | 4 批次放量实证、360 题 65K 四象限基准、20 题模块隔离反事实复盘与 8 条硬避坑 |
| Track B 造题与修复 | [scripts/synth_and_repair_exec_assert.py](scripts/synth_and_repair_exec_assert.py) | 50% `Evol` + 50% `Repo` XML 4 标签造题 + 沙盒/Stub 突变门控 + N 轮 Traceback 修复 + 13-gram 去污 |
| 闭卷蒸馏与单测判分 | [scripts/distill_and_assert_grade.py](scripts/distill_and_assert_grade.py) | 物理剥离参考解与单测的高思考 SSE 蒸馏（品牌词自动重采）+ 隔离沙盒可执行 `assert` 确定性判分 |
| 65K 无偏四象限定标 | [scripts/screen_student_65k.py](scripts/screen_student_65k.py) | `Evol/Repo` 50/50 均衡交错的 65K 四象限筛查（`hard_zpd` / `overthink_compress` / `general_verified`） |
| 存量深挖（Track A1/A2） | [scripts/mine_stock_zpd_tracks.py](scripts/mine_stock_zpd_tracks.py) | Track A1 `Pass@4` 脆弱 ZPD 沙盒提取（严剔 `infra_error`）与 Track A2 毒 `label.py` 干净题面抢救 |
| 5:1 混配与同目录交付 | [scripts/mix_5to1_and_package_delivery.py](scripts/mix_5to1_and_package_delivery.py) | 剔脆弱回放 + 5:1 SUP 配比 + XML/AST/Tokenizer/去污全检 + 生成同目录 `dataset + verifiers.jsonl + verifier.py` |
| 统一校验器模板 | [scripts/verifier_template.py](scripts/verifier_template.py) | 零依赖 CLI + Python API 校验器（模块命名空间隔离防 `__main__` 误杀，`err[-800:]` 尾部回溯保留） |

---

## 标准 6 步工业放量 SOP

> **硬前置纪律**：执行前必读 [references/benchmarks-and-pitfalls.md](references/benchmarks-and-pitfalls.md)。**严禁**用 JSON 包 Python+LaTeX 出题；**严禁**在 32K 截断下宣称 ZPD 难度；**严禁**用裸字符串拼接把候选代码当 `__main__` 跑单测。

### Step 1｜四源异构 XML 4 标签造题 + `[MULTI_ASSERT_DIAG]` 沙盒/微扰门控 + 2 轮自修 + 防雷同去污
- **四源异构防坍缩（告别单一小种子池反复改写）**：扩至 `10K+` 时，采用 **Source A 外源公开高难理科种子（`--mode-source ext_stem`，如 Nemotron/CHIMERA） + Source B 17 个沙盒实装科研库专题（`--extended-topics --max-per-topic 35`） + Source C 存量长尾无单测题升维（`--mode-source stock_assert_upgrade`） + Source D `18%–20%` `Pass@4=4/4` 紧凑（`<=14.5K`）学生真会题稳底盘**，构建 **`20% 稳底盘 : 55% 过思考/高方差 ZPD : 25% 硬盲区`** 三层难度金字塔。
- **反作弊与全断言聚合诊断**：强制 `>=6` 条守恒律/极限/对称性 `assert` + **AST Stub 突变门控** + 可选 **`--numeric-perturb-check`（返回值 `*1.15+0.05` 微扰必挂）**；默认开启 **`[MULTI_ASSERT_DIAG]` 全断言收集重写**，一次沙盒跑完列出全部失败 `assert` 行号与异常，使 2 轮修复可用率从 `57.2%` 跃升至 **`66.8%–69.9%`**；随后过基准 13-gram 去污、专题上限（`--max-per-topic 35`）与归一化 AST Jaccard 去重（`--max-ast-jaccard 0.80`）。

```bash
OUT=./runtime/track_b_batch_k
# 1) 生成
python3 skills/exec-assert-code-synth/scripts/synth_and_repair_exec_assert.py --mode generate \
  --seeds-jsonl /path/to/verified_seeds.jsonl --out-dir "$OUT" \
  --base-url "$SYNTH_BASE_URL" --model "$SYNTH_MODEL" \
  --n-evol 1000 --n-repo 1000 --seed-offset 0 --workers 32

# 2) 沙盒初筛 -> 2 轮 Traceback 修复（每次修后重跑沙盒）-> 13-gram 去污
for round in 1 2; do
  docker run --rm --network none --read-only --tmpfs /tmp:rw,size=4g -e MPLCONFIGDIR=/tmp/mpl \
    -u "$(id -u):$(id -g)" -v "$SKILL_SCRIPTS:/bscripts:ro" -v "$OUT:/work:rw" code-sandbox:local \
    python3 /bscripts/synth_and_repair_exec_assert.py --mode sandbox --out-dir /work --jobs 24 --timeout 12
  python3 skills/exec-assert-code-synth/scripts/synth_and_repair_exec_assert.py --mode repair \
    --out-dir "$OUT" --base-url "$SYNTH_BASE_URL" --model "$SYNTH_MODEL" --workers 32
done
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=4g -e MPLCONFIGDIR=/tmp/mpl \
  -u "$(id -u):$(id -g)" -v "$SKILL_SCRIPTS:/bscripts:ro" -v "$OUT:/work:rw" code-sandbox:local \
  python3 /bscripts/synth_and_repair_exec_assert.py --mode sandbox --out-dir /work --jobs 24 --timeout 12
python3 skills/exec-assert-code-synth/scripts/synth_and_repair_exec_assert.py --mode decontam \
  --out-dir "$OUT" --decontam-dir /path/to/eval_stems_dir
```

### Step 2｜环境代理感知双教师闭卷蒸馏 + 100% 可执行 `assert` 判分
- **物理闭卷与双教师混合**：蒸馏时**彻底丢弃 `reference_solution` 与 `test_suite`**，仅喂干净 `<problem>`（遇品牌词自动静默重采）；支持 `--secondary-model` + `--secondary-ratio 0.20` 哈希混合双教师（如 `DeepSeek` + `Kimi-3.1`），且内置环境代理感知 HTTP 客户端（内网直连、外网自动走 `HTTPS_PROXY`）。
- **零裁判噪声判分**：在离线容器里以模块命名空间（`__name__ = "candidate_solution"`）加载闭卷代码并执行 `test_suite`，同时要求 `finish_reason == "stop"`、无 `NaN/Inf`、无品牌词/裸 `<think>`/嵌套 XML 标签（实测过审率稳定 **`84.4%–87.0%`**）。

```bash
python3 skills/exec-assert-code-synth/scripts/distill_and_assert_grade.py --mode distill \
  --out-dir "$OUT" --base-url "$TEACHER_BASE_URL" --model "$TEACHER_MODEL" --workers 32
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=4g -e MPLCONFIGDIR=/tmp/mpl \
  -u "$(id -u):$(id -g)" -v "$SKILL_SCRIPTS:/bscripts:ro" -v "$OUT:/work:rw" code-sandbox:local \
  python3 /bscripts/distill_and_assert_grade.py --mode grade --out-dir /work --jobs 24 --timeout 12
```

### Step 3｜官方 `65K` 均衡无偏四象限 ZPD 定标与 `+50pt` 黄金验收标尺
- 从放量批次按 `Evol/Repo` 50/50 交错抽取 `300–360` 题，在 `max_tokens=65536`、`wall_timeout=1200s`、相同 `CLEAN_PROD_SYSTEM` 下跑目标学生（如 `Qwen3.8-Next`）`Pass@1`。
- **黄金区分度验收标尺（`5,479` 包独立验收实证）**：理想交付区间为 **基线 `Qwen3.8-Next Pass@1 = 34.5%`（留 ~1/3 会做题稳分布底盘） vs 双教师 `Kimi-3.1 = 85.0%` / `DeepSeek = 87.0%`**，锁定 **`+50.5 ~ +52.5pt` 净提分空间**与 `0/500` 扰动负控零误放。

```bash
python3 skills/exec-assert-code-synth/scripts/screen_student_65k.py --mode infer \
  --out-dir "$OUT" --endpoint "node1=http://127.0.0.1:8000/v1|student-thinking-model|STUDENT_API_KEY|20" \
  --limit 360 --wall-timeout 1200
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=4g -e MPLCONFIGDIR=/tmp/mpl \
  -u "$(id -u):$(id -g)" -v "$SKILL_SCRIPTS:/bscripts:ro" -v "$OUT:/work:rw" code-sandbox:local \
  python3 /bscripts/screen_student_65k.py --mode eval --out-dir /work --jobs 24 --timeout 12
```

### Step 4｜存量深挖（可选并联：Track A1 `Pass@4` + Track A2 无 `label.py` 抢救）
- **Track A1**：从学生 1× 答对池优先挑稀有科研库与长度谷底题补跑 3 轮（构成 `Pass@4`），`mine_stock_zpd_tracks.py --mode eval-a1` 严格剔除 `finish_reason not in ("stop","length")` 的 `infra_error` 后提取真实脆弱 ZPD 题（实测 `27.9%`），并输出 `fragile_ids.json` 清单供 Step 5 从自回放中永久剔除。
- **Track A2**：对曾因原 `label.py` 有 Bug 被丢弃的题池，`mine_stock_zpd_tracks.py --mode audit-a2` 仅审干净题面抢救自包含好题（实测 `35.6%` 题面可救），走闭卷高思考蒸馏 + 跨家族题面验题。

### Step 5｜5:1 监督 Token 混配 + 全量 AST/XML/Tokenizer/去污审计
- 合并所有增量桶 + 从**剔除全部 Track A1 脆弱 ID 后的健康长度（6K–28K）学生正确池**按科学库分层抽入自回放，将监督 Token（`SUP`）精调至 **`5.0:1 (±2%)`**。
- 全量必检：`ast.parse` 0 语法错、`</?(?:meta|problem|reference_code|test_suite)>` XML 残留 0 命中、品牌词/裸 `<think>` 0 命中、基准 13-gram 正文污染 0 命中（豁免纯 LaTeX 公式/矩阵误报）、`template_errors == 0`、`>64K == 0`。

### Step 6｜同目录一体化交付（`dataset + verifiers.jsonl + verifier.py`）
- 用 `mix_5to1_and_package_delivery.py` 在**单一扁平目录**输出：
  1. `dataset_sft_5to1_<N>.jsonl`（每行含全局唯一 **`uuid`** + 纯净 OpenAI `messages`，防 shuffle/分片/跨库合并后与 Verifier 断链；零单测/脚手架残留）；
  2. `verifiers.jsonl`（与训练集逐行 1-to-1 且按 **`uuid`** 精确对齐，显式标注 `executable_assert` vs `sandbox_exec_only`）；
  3. `verifier.py`（拷贝自 `verifier_template.py`，模块命名空间隔离执行 + `err[-800:]` 尾部异常保留，优先按 `uuid` 匹配并兼容 `id`/`row_idx`，同时支持 CLI 与 `from verifier import verify_one`）；
  4. 落盘后运行 `python3 verifier.py --self-test --mode all` 确认 **`100% PASS`**。
