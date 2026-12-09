# posttrain-rsi-ops

面向大模型后训练（SFT / DPO / GRPO）工程落地的 **全链路数据制备与自动化 RSI（Recursive Self-Improvement）闭环平台**：涵盖**上游原始题库精炼与差距驱动造数（`skills/`）**、**四环 RSI 门禁/选点/评测/归因引擎（`rsi/` + `train-ops/`）**、零第三方依赖 **Brain/Worker 多 CLI 编排与零 Token 护栏（`agentfork`）**，以及 **单写者双投影零 Token 运维控制面**。

> 主页与完整演进主线：[zhuojuli.github.io](https://zhuojuli.github.io/)

---

## 核心设计理念

后训练迭代的真正瓶颈往往不在“跑一次训练脚本”，而在**数据脏样本静默进训、15 个防 OOM 中间存档浪费评测卡、评测环境口径漂移导致假涨点、线上回传样本污染下一轮训练集**，以及长程 Agent 协作中的上下文膨胀与凭据泄露。

本仓库全部核心控制逻辑以 **Python 3.10+ 标准库零第三方依赖** 实现（可视化绘图/拼图为可选依赖），用**三层解耦架构**把“数据与评测门禁”、“短命 Worker 编排护栏”与“零 Token 状态控制面”固化为可离线审计的工程合同：

```mermaid
flowchart TD
  subgraph DATA["零、上游数据精炼与差距蒸馏闭环 (skills/)"]
    REFINERY["code-corpus-sft-refinery<br/>沙盒清洗 · 1x 扫题 · 多模型筛毒 · SSE 蒸馏 · 门控导出"]
    GAPLOOP["sft-gap-distill-loop<br/>75/25 物理盲测切池 · B01/B10 诊断 · 插件合成 · 盲测放行"]
    MIX["base-preserving-sft-mix + swift-megatron-sft<br/>监督 token 混配 · 并行/模板测长 · 稳态监控"]
    REFINERY --> MIX
    GAPLOOP --> MIX
  end

  subgraph RSI["一、后训练四环 RSI 闭环 (rsi/ + train-ops/)"]
    R1["Ring 1 · 训前三道数据门禁<br/>red.py check-leak · audit_rules.py<br/>swift_data_gate.py · data_qa_harness.py"] --> R2["Ring 2 · 自描述训练目录与值守<br/>init_train_run.py · sync_train_status.py<br/>registry.py · watch_trigger.py"]
    R2 -->|"Run 终态单次触发"| R3["Ring 3 · 0-GPU 选点 · 同口径评测 · 盲审<br/>ckpt_selector.py · eval_runner.py<br/>eval_compare.py · eval_sanity.py"]
    R3 --> R4["Ring 4 · 回传拆解与红蓝对抗提案<br/>return_audit.py · red.py · blue.py<br/>contract.py (4-file schema + ledger)"]
    R4 -->|"forbidden_keys.json + 定向规格"| R1
  end

  MIX --> R1
  R4 -->|"确认模型短板 -> 定向精炼/造数"| DATA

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
| `rsi/` | **四环后训练 RSI 引擎**：基准零泄露扫描与红蓝契约（`contract.py` / `red.py` / `blue.py`）、0-Token 规则反作弊（`audit_rules.py`）、`ms-swift 4.5.2` SFT/DPO/GRPO 合同门禁（`swift_data_gate.py`）、Map-Reduce 并发沙盒语义质检（`data_qa_tools.py` / `data_qa_harness.py`）、Run 终态触发器与零拷贝权重注册（`watch_trigger.py` / `registry.py`）、0-GPU TensorBoard 智能选点（`ckpt_selector.py`）、同口径评测编排与强制清卡（`eval_runner.py`）、配对符号检验与多角度双基线盲审（`eval_compare.py`）、评测器隔离沙盒自检（`sandbox.py` / `eval_sanity.py` + `Dockerfile.eval`）以及双协议回传样本两段式拆解（`return_audit.py`） |
| `train-ops/scripts/` | **自描述训练目录与 0-Token 值守**：`init_train_run.py` 创建规范化 `run_manifest.json` 目录合同；`sync_train_status.py` 只读校验分片完整性、原子产出 `status.json` 与不可变 `ckpt_ready/<step>.json` |
| `src/agentfork/` | **零依赖 Brain/Worker 编排与 0-Token 护栏**（基于 MIT 协议的 [`aprilvkuo/AgentFork`](https://github.com/aprilvkuo/AgentFork) 扩展）：任务体量自动分流（`core/triage.py`）、DAG 编排与阶段性 Skill / `decisions.md` 注入（`core/orchestrator.py` / `core/skills.py`）、多模型并行盲研与离线验收门禁（`workflows/blind_research.py`）、跨 `agy / claude / codex / pi` 审计（`core/auditor.py`）及可插拔零 Token 护栏（`guards/secret_guard.py` / `guards/scope_guard.py` / `core/context_guard.py`） |
| `dashboard/` | **零 Token 运维控制面**：单写者双视图总看板（`build_master_board.py` / `template.html`，私有 `0700` 全量 + 公开 `0755` 严白名单）、构建前后双次防泄露与体积/权限校验（`validate_workspaces.py`）、周期刷新守护进程（`refresh_loop.py`）与本地固定端口预览中心（`local_preview_hub.py`） |
| `skills/`（核心后训练闭环与方法论 Skill） | • [code-corpus-sft-refinery](skills/code-corpus-sft-refinery/SKILL.md)：10K–100K 噪声代码题库精炼闭环（隔离沙盒清洗、学生 1× SSE 扫题、多模型关思考筛毒/捞回、高思考 SSE 蒸馏、跨家族独立验收与品牌/前言门控三分流导出）<br>• [sft-gap-distill-loop](skills/sft-gap-distill-loop/SKILL.md)：跨领域 6 步差距驱动蒸馏闭环（75/25 物理锁定盲测切池、`B01/B10` 截断/硬伤归因、插件化合成与 ZPD 筛选、五重质检与盲测 A/B 放行）<br>• [base-preserving-sft-mix](skills/base-preserving-sft-mix/SKILL.md) & [swift-megatron-sft](skills/swift-megatron-sft/SKILL.md)：保基座监督 token 混配、`ms-swift 4.5.2/4.6.1` 契约、多机并行与稳态监控脚本（`monitor_megatron_sft.py` / `mcore_gdn_cuda_conv1d_plugin.py`）<br>• [root-cause-forensics](skills/root-cause-forensics/SKILL.md) & [agentfork](skills/agentfork/SKILL.md)：取证式 7 步根因定位（`session_autopsy.py` / `visual_metrics.py`）与 Brain/Worker 派单规范 |
| `config/` · `rules/` · `systemd/` | 声明式工作流模板（`coding-with-skills.json`、`blind-research.json`）、默认配置模板（`agentfork.example.json`、`rsi/config.example.json`）、Brain/Worker 协作规范（`rules/brain-worker.md`）与 5 分钟 `systemd --user` 看门狗定时器 |
| `docs/` | [架构、单写者分区合同与安全门禁详解](docs/ARCHITECTURE.md) |
| `tests/` | **17 套离线回归测试套件（92 passed）**：覆盖 RSI 四环契约/反作弊/门禁/选点/评测/回传拆解、`code-corpus-sft-refinery` 与 `sft-gap-distill-loop` 数据精炼/盲测隔离/导出逻辑、`agentfork` 编排/护栏/盲研/适配器以及双投影防泄露回滚机制 |

---

## 快速上手与 CLI 速查

仓库默认全部运行时路径指向 `./runtime`（或通过环境变量 `POSTTRAIN_OPS_ROOT` / `POSTTRAIN_OPS_CONFIG` 指定；如需本地覆盖可复制 `rsi/config.example.json` 为 `rsi/config.json`，已在 `.gitignore` 中排除）。

```bash
# 1) 查看与演练 agentfork 编排器（纯 stdlib，无需额外安装即可运行）
PYTHONPATH=src python3 -m agentfork.cli --help
PYTHONPATH=src python3 -m agentfork.cli skills
PYTHONPATH=src python3 -m agentfork.cli auto "修复数据门禁边界 bug 并补单测" --verify "pytest -q" --dry-run
PYTHONPATH=src python3 -m agentfork.cli research run \
  --topic "长上下文 SFT 效率方案" \
  --question "CP>1 与 packing 交互会带来哪些瓶颈？" \
  --researcher agy:pro --researcher codex --dry-run

# 2) 初始化标准自描述训练目录（支持离线 --self-test）
python3 train-ops/scripts/init_train_run.py --self-test
python3 train-ops/scripts/init_train_run.py \
  --run-id 20261204-demo-sft --title "Demo SFT Run" \
  --nodes gpu-node-01,gpu-node-02 --gpu-count 16 --register

# 3) 训前数据合同门禁（ms-swift 4.5.2 SFT/DPO/GRPO）
python3 rsi/swift_data_gate.py --help
python3 rsi/data_qa_harness.py --self-test

# 4) 完训 0-GPU TensorBoard 智能选点 + 同口径评测编排 + 配对盲审（均内置 --self-test）
python3 rsi/ckpt_selector.py --self-test
python3 rsi/eval_runner.py --self-test
python3 rsi/eval_compare.py --self-test

# 5) 回传样本两段式拆解（Stage 1 0-Token 确定性解析与零泄露指纹锁盘）
python3 rsi/return_audit.py --help

# 6) 上游原始代码题库精炼 & 差距驱动造数闭环
python3 skills/code-corpus-sft-refinery/scripts/validate_code_corpus.py --help
python3 skills/sft-gap-distill-loop/scripts/gap_loop_cli.py --help
```

如需将 `agentfork` 安装至 `~/.local/bin/agentfork`（默认隔离模式，不修改全局 CLI 配置）：

```bash
./install.sh --dry-run
./install.sh
```

---

## 离线测试验证（无需网络、无需 GPU、零外部 API 调用）

全部 17 套单元测试套件仅使用合成测试夹具与本地临时目录，完全离线可复现：

```bash
# 全仓 17 套回归测试（92 passed，含 skills/sft-gap-distill-loop/tests）
PYTHONPATH=src python3 -m pytest -q

# 核心模块内置 CLI 离线自检
python3 train-ops/scripts/init_train_run.py --self-test
python3 rsi/ckpt_selector.py --self-test
python3 rsi/eval_runner.py --self-test
python3 rsi/eval_compare.py --self-test
python3 rsi/data_qa_harness.py --self-test
```

---

## 诚实边界与状态说明

- **已验证产出**：
  - 上游数据生产与精炼（`code-corpus-sft-refinery` 的沙盒清洗 / 严格符号抽取 / 品牌与标签门控导出、`sft-gap-distill-loop` 的 75/25 物理盲测切池与去污放行）、训前数据三道门禁（零泄露指纹扫描 + 0-Token 规则反作弊 & `swift_data_gate` + 并发沙盒 Map-Reduce 语义质检）、标准训练目录与分片完整性值守、Run 终态收口触发与 0-GPU TensorBoard 选点、配对符号检验与多角度盲审、双协议回传样本 Stage-1 拆解、`agentfork` 编排与零 Token 护栏，以及双投影看板防泄露与回滚机制均已覆盖完整离线测试（**92 passed**）。
- **需要用户按环境对接的边界**：
  - 真实 GPU 起服评测（`rsi/eval_runner.py`）、并发 LLM 语义质检与视觉盲审（`rsi/data_qa_harness.py` / `rsi/eval_compare.py` / `rsi/return_audit.py --deep-review`）以及外部榜单回查，需通过 `.env` / 环境变量注入自定义的 OpenAI 兼容端点、模型镜像、评测脚本适配器与密钥（参见 [.env.example](.env.example)）。
  - 本仓库不自动修改 `champions.json`、不自动提交外部评测榜单、不自动删除中间存档——所有高风险变更均保留人工审批边界。
- **公开脱敏范围**：
  - 本仓库为全新整理的脱敏开源版，不含真实训练语料、实验账本（`rsi_ledger.jsonl` / `rounds/`）、生产 `.env`、内部集群主机名/IP/网关或私有提交平台脚本。所有默认安全正则均保留真实工程检出能力，默认样例与测试夹具均使用合成占位值，并支持通过环境变量注入团队自定义规则。

---

## License & Attribution

- 本仓库采用 **MIT License**（见 [LICENSE](LICENSE)）。
- `src/agentfork/` 基于 [`aprilvkuo/AgentFork`](https://github.com/aprilvkuo/AgentFork)（MIT，基线 `c285fd7`）整合与扩展，完整上游归属与扩展清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
