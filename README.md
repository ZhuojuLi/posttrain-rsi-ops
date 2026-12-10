# posttrain-rsi-ops

面向大模型后训练（Thinking SFT / DPO / GRPO / RLVR）工程落地的 **全链路数据自动化闭环与 RSI（Recursive Self-Improvement）运维平台**：涵盖**上游三件套自动化数据精炼、自验证造题与跨领域/多模态分流闭环（`skills/`）**、**四环 RSI 门禁/选点/评测/归因引擎（`rsi/` + `train-ops/`）**、零第三方依赖 **Brain/Worker 多 CLI 编排与零 Token 护栏（`agentfork`）**，以及 **单写者双投影零 Token 运维控制面**。

> - 主页与完整演进主线：[zhuojuli.github.io](https://zhuojuli.github.io/)
> - **必读通俗详解指南**：[**通俗详解版：大模型后训练数据自动化闭环三件套与预期收益指南**](docs/POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md)（一次讲透为什么严禁喂答案重写 CoT、什么是粉红大象效应与 Arm A v2 中性原理卡 + 四层去脚手架零痕迹门禁、外网中断零自偏见降级隔离协议、AST 空壳突变与 `<1%` 换金标负对照、为什么 **PPL 只做二维分桶选样排雷绝不一刀切误杀短答案**、**2026 H2 三轴多标签跨基准能力坐标体系（`C1..C6 × 学科/模态 × M1..M4`，`0.00pp` 零顺序漂移 + `B1..B7` 兼容）**、`Pass@4 + k=16` 零重叠 SFT/RLVR 路由，以及如何用视觉三段式与同题零成本 `Stop-DPO` 同时治愈多模态偷懒看图与纯文本 `64K+` 自我怀疑截断）

---

## 核心设计理念

后训练迭代的真正瓶颈往往不在“跑一次训练脚本”，而在**野生题库脏金标与喂答案伪推导污染权重、单测注水导致强化学习钻空子、预处理静默抹空长 `<think>` 或裸短答 PPL 误杀 95% 精炼理科题、15 个防 OOM 中间存档浪费评测卡、评测环境口径漂移导致假涨点**，以及长程 Agent 协作中的上下文膨胀与凭据泄露。

本仓库全部核心控制逻辑以 **Python 3.10+ 标准库零第三方依赖** 实现（`sympy`、HuggingFace `transformers` 与可视化绘图为可选增强），用**四层解耦架构**把“上游数据自动化生产与零重叠路由”、“四环评测与门禁”、“短命 Worker 编排护栏”与“零 Token 状态控制面”固化为可离线审计的工程合同：

```mermaid
flowchart TD
  subgraph DATA["零、上游后训练数据自动化闭环三件套 (skills/)"]
    REFINERY["code-corpus-sft-refinery<br/>存量题库沙盒清洗 · 多模型筛毒 · 品牌重采 · 双错 Arm A v2 六门控抢救"]
    SYNTH["exec-assert-code-synth<br/>双路 XML 可执行 assert 造题 · AST 空壳突变 + 2 轮自修 · 65K 定标 · 同目录 Verifier"]
    CLOSED["posttrain-closed-loop<br/>零矩阵误报/多模态去污 · Stage 0.5 带思考分桶 PPL 排雷 · 十类/CAS/Rubric <1% 负对照<br/>2026 H2 三轴多标签 C1..C6 能力归因 · 4 层剥卡零痕迹门禁 & 零成本 Stop-DPO · 0 重叠 SFT/RLVR 分流 + D² 核心集 · 65K 安全 Swift 预检"]
    GAPLOOP["sft-gap-distill-loop + base-preserving-sft-mix + swift-megatron-sft<br/>75/25 物理盲测切池 · 5:1 监督 token 保基座混配 · 多机稳态监控"]
    REFINERY --> CLOSED
    SYNTH --> CLOSED
    GAPLOOP --> CLOSED
  end

  subgraph RSI["一、后训练四环 RSI 闭环 (rsi/ + train-ops/)"]
    R1["Ring 1 · 训前三道数据门禁<br/>red.py check-leak · audit_rules.py<br/>swift_data_gate.py · data_qa_harness.py"] --> R2["Ring 2 · 自描述训练目录与值守<br/>init_train_run.py · sync_train_status.py<br/>registry.py · watch_trigger.py"]
    R2 -->|"Run 终态单次触发"| R3["Ring 3 · 0-GPU 选点 · 同口径评测 · 盲审<br/>ckpt_selector.py · eval_runner.py<br/>eval_compare.py · eval_sanity.py"]
    R3 --> R4["Ring 4 · 回传拆解与红蓝对抗提案<br/>return_audit.py · red.py · blue.py<br/>contract.py (4-file schema + ledger)"]
    R4 -->|"forbidden_keys.json + 定向规格"| R1
  end

  CLOSED --> R1
  R4 -->|"确认模型短板 -> 定向精炼/造题/分流"| DATA

  subgraph FORK["二、Brain/Worker 编排与 0-Token 护栏 (src/agentfork/)"]
    TRIAGE["triage.py (Small/Medium/Large)"] --> ORCH["orchestrator.py + skills.py<br/>DAG 调度 · 按阶段挂载 Skill/Decisions"]
    ORCH --> ADAPTERS["adapters/ (agy · claude · codex · pi)<br/>workflows/blind_research.py 并行盲研"]
    GUARDS["0-Token PreToolUse 护栏<br/>secret_guard · scope_guard · context_guard · 4x guard"] -.-> ADAPTERS
  end

  subgraph OPS["三、0-Token 运维控制面 (dashboard/)"]
    LOOP["refresh_loop.py 定时采集"] --> BOARD["build_master_board.py + template.html<br/>私有 0700 / 公开白名单 0755 双投影"]
    BOARD --> VAL["validate_workspaces.py<br/>防泄露门禁 + 失败原子回滚"]
    HUB["local_preview_hub.py<br/>固定端口预览挂载与僵尸清理"]
  end

  R2 -.->|"D/train/ (Sole-Writer)"| LOOP
  R4 -.->|"D/rsi/ (Immutable Receipts)"| LOOP
  ORCH -.->|"调度短命只读/执行 Worker"| RSI
```

---

## 核心模块总览

| 目录 | 定位与核心能力 |
|---|---|
| `skills/`（**自动化数据闭环三件套**与训练方法论 Skill） | • [**posttrain-closed-loop**](skills/posttrain-closed-loop/SKILL.md)：跨领域（STEM / HLE / 多模态视觉 / 科研代码 / 开放简答 / Agent）Thinking SFT + Stop-DPO + RLVR 自动化闭环总控——零矩阵/import 误报且支持多模态块的去污防火墙（`decontaminate_v2.py`）、**Stage 0.5 带 `<think>` 上下文的零生成二维分桶 PPL 异常选样排雷（`ppl_anomaly_prescreen.py`，只按 `uuid` 分桶排雷绝不一刀切误杀短答案）**、十类规则/SymPy+AST 符号 CAS/加权原子 Rubric 校验与 `<1%` 负对照（`typed_verifier.py`）、**2026 H2 三轴多标签跨基准能力坐标归因器（`universal_taxonomy_mapper.py`，并行评估 `C1..C6` 原子能力 × `5 大学科/4 模态` × `M1..M4` 失效机制，`0.00pp` 顺序置换零漂移、3-View 焦点单元 L2 下钻，并兼容 `B1..B7 + B0` 处方桶）**、**4 层去脚手架零痕迹门禁 + 兄弟轨迹自动替换 + 同题零成本 `Stop-DPO` 配对构建器（`scaffold_hygiene_and_stop_dpo.py`）与外网中断零自偏见降级隔离协议**、`fcntl.flock` 崩溃自愈 + `k=16` 选择题二项检验 + `0/4` 盲解清毒抢救 vs `1–3/4` 零重叠 SFT/RLVR 路由 + D² 多样性核心集 `TV < 0.043`（`partition_and_d2_curate.py`）、65K 安全 `<think>` / NFC / 短答 PPL 保护预检（`swift_prep_and_audit.py`）及**零依赖 `16:9` 横屏宽幅（`1420px / SVG 1240`）纯图表汇报生成器（`render_widescreen_report.py`）**<br>• [**exec-assert-code-synth**](skills/exec-assert-code-synth/SKILL.md)：1K–10K+ 四源异构可执行 `assert` 科学编程造题与同目录交付工厂——外源理科/17 个科研库专题（`<=35` 题/专题）/存量长尾升维 XML 4 标签造题、**`[MULTI_ASSERT_DIAG]` 全断言聚合诊断（2 轮修复可用率 `57.2% -> 66.8%–69.9%`）+ AST 空壳突变/数值微扰门禁 + 归一化 AST 去重**（`synth_and_repair_exec_assert.py`）、环境代理感知双教师混合闭卷蒸馏判分（`distill_and_assert_grade.py`）、65K 四象限 ZPD 定标与 `+52.5pt` 黄金区分度标尺（`Qwen3.8-Next 34.5% vs Kimi-3.1 85.0% / DeepSeek 87.0%`，`screen_student_65k.py`）、存量 `Pass@4` 脆弱深挖（`mine_stock_zpd_tracks.py`）、`5:1` 监督 Token 混配与模块隔离 `err[-800:]` 单目录 `uuid` 对齐打包（`mix_5to1_and_package_delivery.py` / `verifier_template.py`）<br>• [**code-corpus-sft-refinery**](skills/code-corpus-sft-refinery/SKILL.md)：10K–100K 噪声存量代码题库精炼与双错抢救闭环——隔离沙盒清洗、学生 1× SSE 扫题、多模型关思考筛毒/捞回、高思考闭卷蒸馏、三分流导出，以及**品牌词零 Hint 重采与双错硬骨头 Arm A v2 去粉红大象中性科学规格 + 6 道硬门控无泄密抢救**（`rescue_step0_and_diff.py` ～ `rescue_step4_six_gates.py`）<br>• [**sft-gap-distill-loop**](skills/sft-gap-distill-loop/SKILL.md)：跨领域 6 步差距驱动蒸馏闭环（75/25 物理锁定盲测切池、`B01/B10` 截断/硬伤归因、插件化合成与盲测 A/B 放行）<br>• [**base-preserving-sft-mix**](skills/base-preserving-sft-mix/SKILL.md) & [**swift-megatron-sft**](skills/swift-megatron-sft/SKILL.md)：保基座监督 token 混配、`ms-swift 4.5.2/4.6.1` 契约、多机并行与稳态监控脚本<br>• [**root-cause-forensics**](skills/root-cause-forensics/SKILL.md) & [**agentfork**](skills/agentfork/SKILL.md)：取证式 7 步根因定位与 Brain/Worker 派单规范 |
| `rsi/` | **四环后训练 RSI 引擎**：基准零泄露扫描与红蓝契约（`contract.py` / `red.py` / `blue.py`）、0-Token 规则反作弊（`audit_rules.py`）、`ms-swift 4.5.2` SFT/DPO/GRPO 合同门禁（`swift_data_gate.py`）、Map-Reduce 并发沙盒语义质检（`data_qa_tools.py` / `data_qa_harness.py`）、Run 终态触发器与零拷贝权重注册（`watch_trigger.py` / `registry.py`）、0-GPU TensorBoard 智能选点（`ckpt_selector.py`）、同口径评测编排与强制清卡（`eval_runner.py`）、配对符号检验与多角度双基线盲审（`eval_compare.py`）、评测器隔离沙盒自检（`sandbox.py` / `eval_sanity.py` + `Dockerfile.eval`）以及双协议回传样本两段式拆解（`return_audit.py`） |
| `train-ops/scripts/` | **自描述训练目录与 0-Token 值守**：`init_train_run.py` 创建规范化 `run_manifest.json` 目录合同；`sync_train_status.py` 只读校验分片完整性、原子产出 `status.json` 与不可变 `ckpt_ready/<step>.json` |
| `src/agentfork/` | **零依赖 Brain/Worker 编排与 0-Token 护栏**（基于 MIT 协议的 [`aprilvkuo/AgentFork`](https://github.com/aprilvkuo/AgentFork) 扩展）：任务体量自动分流（`core/triage.py`）、DAG 编排与阶段性 Skill / `decisions.md` 注入（`core/orchestrator.py` / `core/skills.py`）、多模型并行盲研与离线验收门禁（`workflows/blind_research.py`）、跨 `agy / claude / codex / pi` 审计（`core/auditor.py`）及可插拔零 Token 护栏（`guards/secret_guard.py` / `guards/scope_guard.py` / `core/context_guard.py`） |
| `dashboard/` | **零 Token 运维控制面**：单写者双视图总看板（`build_master_board.py` / `template.html`，私有 `0700` 全量 + 公开 `0755` 严白名单）、构建前后双次防泄露与体积/权限校验（`validate_workspaces.py`）、周期刷新守护进程（`refresh_loop.py`）与本地固定端口预览中心（`local_preview_hub.py`） |
| `config/` · `rules/` · `systemd/` | 声明式工作流模板（`coding-with-skills.json`、`blind-research.json`）、默认配置模板（`agentfork.example.json`、`rsi/config.example.json`）、Brain/Worker 协作规范（`rules/brain-worker.md`）与 5 分钟 `systemd --user` 看门狗定时器 |
| `docs/` | • [**通俗详解版：大模型后训练数据自动化闭环三件套与预期收益指南**](docs/POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md)<br>• [架构、单写者分区合同与安全门禁详解](docs/ARCHITECTURE.md) |
| `tests/` | **19 套离线回归测试套件（127 passed）**：全面覆盖 `posttrain-closed-loop`（零矩阵误报/多模态去污、带思考二维分桶 PPL 排雷、十类题型/CAS/Rubric 与 `<1%` 负对照、三轴多标签 `C1..C6 × Subject/Modality × M1..M4` 零顺序漂移与 3-View 焦点归因、四层去脚手架零痕迹门禁与兄弟自动替换、同题零成本 `Stop-DPO`、`k=16` 二项检验与零重叠 SFT/RLVR 分流、D² `TV < 0.043` 与 SHA256 回放、65K 安全 Swift 预检）、`exec-assert-code-synth`（XML 造题、AST 空壳突变、模块隔离 `err[-800:]` Verifier、`5:1` 单目录打包）、`code-corpus-sft-refinery`（沙盒清洗、严格符号抽取、Arm A v2 六门控无泄密抢救）、`sft-gap-distill-loop`、RSI 四环引擎、`agentfork` 编排护栏及双投影防泄露回滚机制 |

---

## 快速上手与 CLI 速查

仓库默认全部运行时路径指向 `./runtime`（或通过环境变量 `POSTTRAIN_OPS_ROOT` / `POSTTRAIN_OPS_CONFIG` 指定；如需本地覆盖可复制 `rsi/config.example.json` 为 `rsi/config.json`，已在 `.gitignore` 中排除）。

```bash
# 1) 跨领域/多模态自动化后训练闭环 (posttrain-closed-loop)
python3 skills/posttrain-closed-loop/scripts/decontaminate_v2.py --help
python3 skills/posttrain-closed-loop/scripts/ppl_anomaly_prescreen.py --help
python3 skills/posttrain-closed-loop/scripts/typed_verifier.py --selftest --neg-control
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py --selftest
python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py --selftest
python3 skills/posttrain-closed-loop/scripts/render_widescreen_report.py --selftest
python3 skills/posttrain-closed-loop/scripts/partition_and_d2_curate.py --help
python3 skills/posttrain-closed-loop/scripts/swift_prep_and_audit.py --help
python3 skills/posttrain-closed-loop/scripts/render_widescreen_report.py --selftest

# 2) 自带可执行 assert 造题工厂 & 存量题库双错 Arm A v2 六门控抢救
python3 skills/exec-assert-code-synth/scripts/synth_and_repair_exec_assert.py --help
python3 skills/exec-assert-code-synth/scripts/mix_5to1_and_package_delivery.py --help
python3 skills/exec-assert-code-synth/scripts/verifier_template.py --help
python3 skills/code-corpus-sft-refinery/scripts/validate_code_corpus.py --help
python3 skills/code-corpus-sft-refinery/scripts/rescue_step4_six_gates.py --help
python3 skills/sft-gap-distill-loop/scripts/gap_loop_cli.py --help

# 3) 查看与演练 agentfork 编排器（纯 stdlib，自动发现全部 8 个内置 Skill）
PYTHONPATH=src python3 -m agentfork.cli --help
PYTHONPATH=src python3 -m agentfork.cli skills
PYTHONPATH=src python3 -m agentfork.cli auto "修复数据门禁边界 bug 并补单测" --verify "pytest -q" --dry-run

# 4) 初始化标准自描述训练目录 + 训前合同门禁 + 完训 0-GPU 选点评测自检
python3 train-ops/scripts/init_train_run.py --self-test
python3 rsi/swift_data_gate.py --help
python3 rsi/data_qa_harness.py --self-test
python3 rsi/ckpt_selector.py --self-test
python3 rsi/eval_runner.py --self-test
python3 rsi/eval_compare.py --self-test
python3 rsi/return_audit.py --help
```

如需将 `agentfork` 安装至 `~/.local/bin/agentfork`（默认隔离模式，不修改全局 CLI 配置）：

```bash
./install.sh --dry-run
./install.sh
```

---

## 离线测试验证（无需网络、无需 GPU、零外部 API 调用）

全部 19 套单元测试套件仅使用合成测试夹具与本地临时目录，完全离线可复现：

```bash
# 全仓 19 套回归测试（127 passed，含三件套闭环与 skills/sft-gap-distill-loop/tests）
PYTHONPATH=src python3 -m pytest -q

# 核心模块内置 CLI 离线自检与负对照审计
python3 skills/posttrain-closed-loop/scripts/typed_verifier.py --selftest --neg-control
python3 skills/posttrain-closed-loop/scripts/universal_taxonomy_mapper.py --selftest
python3 skills/posttrain-closed-loop/scripts/scaffold_hygiene_and_stop_dpo.py --selftest
python3 skills/posttrain-closed-loop/scripts/render_widescreen_report.py --selftest
python3 train-ops/scripts/init_train_run.py --self-test
python3 rsi/ckpt_selector.py --self-test
python3 rsi/eval_runner.py --self-test
python3 rsi/eval_compare.py --self-test
python3 rsi/data_qa_harness.py --self-test
```

---

## 诚实边界与状态说明

- **已验证产出**：
  - 上游后训练数据自动化闭环三件套（`posttrain-closed-loop` 的零矩阵误报多模态去污、带思考二维分桶 PPL 选样排雷、十类题型/CAS/原子 Rubric 校验与 `<1%` 负对照、2026 H2 三轴多标签跨基准能力坐标归因器 `C1..C6 × Subject/Modality × M1..M4`、四层去脚手架零痕迹门禁与同题零成本 `Stop-DPO` 配对器、断网零自偏见降级隔离协议、`k=16` 二项检验与零重叠 SFT/RLVR 路由、D² 核心集 `TV < 0.043` 与 SHA256 回放、65K 安全 Swift 归一化预检；`exec-assert-code-synth` 的双路 XML 造题、AST 空壳突变门禁、模块隔离 `err[-800:]` Verifier 与 `5:1` 单目录 `uuid` 打包；`code-corpus-sft-refinery` 的沙盒清洗、严格符号抽取与双错 Arm A v2 六门控无泄密抢救）、`sft-gap-distill-loop` 物理盲测切池、训前数据三道门禁、标准训练目录值守、0-GPU TensorBoard 选点、配对盲审、双协议回传拆解、`agentfork` 编排护栏与双投影看板回滚机制均已覆盖完整离线测试（**127 passed**）。
- **需要用户按环境对接的边界**：
  - 真实 GPU 起服评测与零生成 `prompt_logprobs` 打分（`rsi/eval_runner.py` / `ppl_anomaly_prescreen.py score`）、并发 LLM 蒸馏/筛毒/语义质检/盲审以及外部榜单回查，需通过 CLI 参数或 `.env` / 环境变量注入自定义的 OpenAI/vLLM 兼容端点、本地 Tokenizer 目录、模型镜像与密钥（参见 [.env.example](.env.example)）。
  - 本仓库不自动修改 `champions.json`、不自动按原始 PPL 阈值静默删题、不自动提交外部评测榜单、不自动删除中间存档——所有高风险变更均保留人工或确定性门禁审批边界。
- **公开脱敏范围**：
  - 本仓库为全新整理的脱敏开源版，不含真实训练语料、实验账本（`rsi_ledger.jsonl` / `rounds/`）、生产 `.env`、内部集群主机名/IP/网关或私有提交平台脚本。所有默认安全正则均保留真实工程检出能力，默认样例与测试夹具均使用合成占位值，并支持通过环境变量注入团队自定义规则。

---

## License & Attribution

- 本仓库采用 **MIT License**（见 [LICENSE](LICENSE)）。
- `src/agentfork/` 基于 [`aprilvkuo/AgentFork`](https://github.com/aprilvkuo/AgentFork)（MIT，基线 `c285fd7`）整合与扩展，完整上游归属与扩展清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
