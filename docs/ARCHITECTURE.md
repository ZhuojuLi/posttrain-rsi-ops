# 架构与状态分区设计（`posttrain-rsi-ops`）

本文档说明仓库内四大协同层（**上游数据精炼与训练方法论 `skills/`**、**四环后训练 RSI 闭环**、**`agentfork` Brain/Worker 编排与零 Token 护栏**、**零 Token 运维控制面与双投影看板**）的边界划分、单写者合同、不可变回执机制与安全门禁。

---

## 0. 上游数据精炼、自动化造数闭环与取证规范（`skills/`）

> 通俗详解与预期收益全景指南见 [**`docs/POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md`**](POSTTRAIN_DATA_CLOSED_LOOP_GUIDE.md)。

1. **[`code-corpus-sft-refinery`](../skills/code-corpus-sft-refinery/SKILL.md)**：面向 10K–100K 已有噪声代码题库的全流程精炼与双错抢救引擎（`validate_code_corpus.py` 沙盒实跑 Label 与前言清洗 → `sweep_student_sse.py` 多端点流式 1× 扫题 → `exec_and_judge_untruncated.py` 低争抢执行与反引号严格符号抽取 → `screen_toxic_multimodel.py` 多模型关思考毒题筛查与捞回 → `distill_teacher_sse.py` 高思考 SSE 蒸馏 → `verify_and_export_sft.py` 沙盒+跨家族验收与三分流导出 → `rescue_step0_and_diff.py` / `rescue_step2_neutral_specs.py` / `rescue_step3_generate_v2.py` / `rescue_step4_six_gates.py` 品牌词零 Hint 回收与双错硬骨头 **Arm A v2 去粉红大象中性科学规格 + 6 道硬门控** 抢救）。
2. **[`exec-assert-code-synth`](../skills/exec-assert-code-synth/SKILL.md)**：面向 1K–10K+ 自带可执行 `assert` 科学编程题的水平扩量与同目录 Verifier 交付引擎（`synth_and_repair_exec_assert.py` 双路 XML 4 标签造题 + AST `return None` 空壳突变反注水门禁 + 2 轮 Traceback 自修 + 13-gram 去污 → `distill_and_assert_grade.py` 物理剥离单测闭卷蒸馏与模块隔离判分 → `screen_student_65k.py` 官方 65K 四象限 ZPD 定标 → `mine_stock_zpd_tracks.py` 存量 `Pass@4` 脆弱题深挖与无标签抢救 → `mix_5to1_and_package_delivery.py` + `verifier_template.py` `5:1` 监督 Token 混配、`uuid` 1:1 对齐单目录打包与 `err[-800:]` 尾部回溯保留）。
3. **[`posttrain-closed-loop`](../skills/posttrain-closed-loop/SKILL.md)**：跨领域（STEM / HLE / 多模态视觉 / 科研代码 / 开放简答 / Agent）Thinking SFT + Stop-DPO + RLVR 自动化数据闭环总控（`decontaminate_v2.py` 零矩阵/import 误报 + 多模态块解析去污防火墙 → `ppl_anomaly_prescreen.py` 带 `<think>` 上下文的零生成 `prompt_logprobs` 边界对齐打分与 `uuid` 严格关联 `turn_type × length_bucket` 二维分桶异常选样排雷 → `typed_verifier.py` 十类确定性/SymPy+AST 符号 CAS/加权原子 Rubric 校验器与 `<1%` 换金标负对照门禁 → `universal_taxonomy_mapper.py` **2026 H2 三轴多标签跨基准能力坐标归因器（`C1..C6 × Subject/Modality × M1..M4`，`0.00pp` 顺序零漂移 + 3-View 焦点下钻 + `B1..B7` 兼容）** → `partition_and_d2_curate.py` + `scaffold_hygiene_and_stop_dpo.py` `fcntl.flock` 崩溃自愈、`k=16` 选择题二项分布去猜中、`0/4` 盲审抢救四层去脚手架零痕迹门禁与兄弟自动替换（及断网零自偏见降级隔离）、同题零成本 `Stop-DPO` 配对导出、`1–3/4` `uuid` 哈希零重叠 SFT/RLVR 切分 + D² 多样性核心集 `TV < 0.043` 与 SHA256 回放锁死 → `swift_prep_and_audit.py` 65K 安全 `<think>` 上限、`NFC` 归一化、`tools` 安全默认与禁裸短答 PPL 误杀预检）。
4. **[`sft-gap-distill-loop`](../skills/sft-gap-distill-loop/SKILL.md)**：面向新领域的差距驱动 6 步造数闭环（`gap_loop_cli.py` + `plugin_base.py` + `llm_gateway.py`），强制 75% Drive / 25% `chmod a-w` 物理锁死盲测隔离、`B01/B10` 截断与能力归因、失效骨架换载体合成、五重质检与 25% 盲测 A/B 放行。
5. **[`base-preserving-sft-mix`](../skills/base-preserving-sft-mix/SKILL.md) & [`swift-megatron-sft`](../skills/swift-megatron-sft/SKILL.md)**：按实际监督 token 核算混合配比、对齐 `ms-swift 4.5.2/4.6.1` 契约与 `disable_ignore_empty_think=False` 掩码规范、多机并行微批核算与 `monitor_megatron_sft.py` 稳态监控。
6. **[`root-cause-forensics`](../skills/root-cause-forensics/SKILL.md)**：7 步取证式根因定位方法论（`session_autopsy.py` + `visual_metrics.py`）与 L1–L4 反事实证真协议。

---

## 1. 单写者运行时分区合同（Code Plane `R/` vs Runtime Plane `D/`）

所有自动化脚本遵循严格的 **单写者（Sole-Writer）+ 禁软链链（No-Symlink-Chain）+ 原子替换（Atomic Replace）** 契约。路径统一由 `rsi/config.example.json`（或本地覆盖 `rsi/config.json` / `$POSTTRAIN_OPS_CONFIG`）声明，并按 `$POSTTRAIN_OPS_ROOT`（默认仓库根目录）解析：

| 分区 | 唯一写者 | 只读消费方 | 关键安全约束 |
|---|---|---|---|
| `R/{src,rsi,train-ops,dashboard,skills}/` | 研发 / 人工提交 | `train-ops`, `rsi`, `dashboard` | 受 Git 管控；单文件体积上限 5 MiB |
| `D/train/` (`registry.json`, `runs/<id>/status.json`, `ckpt_ready/`) | `train-ops/scripts/sync_train_status.py` & `init_train_run.py` | `dashboard`, `rsi/watch_trigger.py`, `rsi/eval_runner.py` | `status.json <= 256 KiB`；`reserved_gpus` 供评测编排器硬避让 |
| `D/inbox/` & `D/approvals/` | 人工操作者 | `rsi`, `train-ops`, `dashboard` | 自动流程绝不伪造审批或静默晋级 `champions.json` |
| `D/rsi/` (`state.json`, `rounds/`, `rsi_ledger.jsonl`, `negative_memory.jsonl`) | `rsi/{red,blue,watch_trigger}.py` | `dashboard`, 人工 | `flock` 串行化；4 文件契约 + 不可变 canonical JSON 回执 |
| `D/board/{private,public}/` | `dashboard/build_master_board.py` | 私有端 (`0700`) / 公开端 (`0755`) | 公开视图从空字典按白名单重建，构建前后双次合规校验 + 失败自动回滚 |

---

## 2. 后训练四环 RSI 闭环细节

### Ring 1：训前三道数据门禁（防泄露 + 反作弊 + 并发沙盒语义质检）

1. **门禁 1 — 基准零泄露扫描（`rsi/red.py check-leak`）**：
   - 基于 `rsi/contract.py` 的规范化文本指纹（`canonical_task_keys`），剥离包装提示词与 header 后按多粒度哈希索引匹配；
   - 单次流式扫描同时计算文件 `sha256`、`rows_scanned` 与 `reached_eof`，产出不可变 `leak_receipt.json`。
2. **门禁 2 — 0-Token 规则反作弊与合同审计（`rsi/audit_rules.py` + `rsi/swift_data_gate.py`）**：
   - `audit_rules.py`：检测沙盒逃逸、外网补丁抓取、评测器篡改、推理-外泄链、零回显凭据泄露、逐字死循环与工具白名单越界；支持 `verify_training_dual_gates` 将 `data_manifest` + `leak_receipt` + `data_audit_receipt` 按 `sha256`/行数/`reached_eof` 三方强绑定。
   - `swift_data_gate.py`：针对 `ms-swift 4.5.2` SFT/DPO/GRPO 语料，校验双份 tools 注入、`<image>` 计数、`tool_call` JSON 合法性、并行 tool_call loss 一致性、`<think>` 标签边界、占位符/私有路径泄露与 3D 兼容规则。
3. **门禁 3 — Map-Reduce 并发沙盒语义质检（`rsi/data_qa_tools.py` + `rsi/data_qa_harness.py`）**：
   - Stage 1（0-Token）：单遍构建字节偏移索引、按通道分层抽样并自动脱敏凭据片段（`<redacted_credential_text>`），提供 `O(1)` `fetch` 与 `query` 工具；
   - Stage 2（Map）：并发派发隔离配置目录的只读 Slice Worker，限制探针次数并在超时时按进程组 `SIGKILL` 回收；
   - Stage 3（Reduce）：确定性聚合 `QA_REPORT.md`、`qa_report.json` 与 `input_sha256` 绑定的不可变回执。

### Ring 2：自描述标准训练目录与 0-Token 值守

- `train-ops/scripts/init_train_run.py` 为每次训练生成统一目录合同 `<runs_root>/<run_id>/{run_manifest.json, config/, logs/, tensorboard/, checkpoints/, selection/}`，并可选写入 `D/train/registry.json` 与 TensorBoard 软链。
- `train-ops/scripts/sync_train_status.py` 与 `rsi/registry.py` 只读扫描训练目录、校验 safetensors 分片完整性与 tokenizer 完备性（零拷贝权重），原子更新 `status.json` 与不可变 `ckpt_ready/<step>.json`。
- `rsi/watch_trigger.py` 按 Run 终态单次收口触发：训练运行中的中间 checkpoint 仅视为防 OOM 续训存档，不会逐档触发评测；仅当训练进入终态且 `reserved_gpus` 清零后发出 1 条 `pending_run_selections`。

### Ring 3：0-GPU 选点、同口径评测编排与双基线配对盲审

- **`rsi/ckpt_selector.py`**（0-GPU / 0-Token）：解析原生 TensorBoard `tfevents`（回退 `logging.jsonl`），综合 3 点平滑 `eval/loss`、训练/验证泛化差、`grad_norm` 尖峰窗口与进度阈值，从全量存档中硬限精选 `<=2` 个候选点，输出 `tb_selection.png`、`SELECTION.md`、`eval_request.json` 与只读冗余存档盘点清单。
- **`rsi/eval_runner.py`**：执行 `redlines.forbidden_hosts` 检查 + `D/train` `reserved_gpus` 避让 + `nvidia-smi` 空卡分配；锁定同口径服务合同（`effective_serving_config.json`，含 `chat_template_sha256`、`vllm_image`、`tp_size`、`seed`）；起隔离临时容器并经由 `try/finally` 强制回收显存并落盘 `gpu_release_receipt.json`。
- **`rsi/eval_compare.py`**：逐题配对硬评分 + 精确单侧符号检验 + 环境一致性防混杂门禁（任一合同字段不一致直接标 `INCONCLUSIVE`）；可选启用多角度视觉/文本匿名换位多数票盲审，输出双基线（`vs_base` + `vs_champion`）裁决、`COMPARISON.md` 与零 CDN 多角度侧边看图页 `showcase/index.html`。
- **`rsi/sandbox.py` + `rsi/eval_sanity.py` + `Dockerfile.eval`**：在资源/超时隔离沙盒中运行评测器四项合成自检（`golden_good`、`empty_response`、`budget_truncation`、`infinite_loop`），确保评测器本身未漂移。

### Ring 4：回传样本双段拆解与红蓝对抗演进

- **`rsi/return_audit.py`**：
  - Stage 1（0-Token）：解析 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 双协议 SSE 流，执行工程健康体检、按 `is_reverse` 精确还原五维裁判矩阵、剥离请求头与凭据生成 `case_dossiers.md`，并落盘零泄露指纹索引 `forbidden_keys.json`（`do_not_train: true`）；
  - Stage 2（可选隔离复盘）：仅基于脱敏案卷与统计摘要输出逐题归因与防基准污染的定向造数规格（`do_not_copy_benchmark_prompt: true`）。
- **`rsi/red.py` & `rsi/blue.py` & `rsi/contract.py`**：以 4 个不可变契约文件（`suite_manifest.json`、`weakness_report.json`、`regression_delta.json`、`next_round_proposal.json`）串联每轮红蓝对抗，配合只追加的 `rsi_ledger.jsonl` 与 `negative_memory.jsonl` 防止重复踩坑。

---

## 3. `agentfork` 编排内核与零 Token 护栏（`src/agentfork/`）

纯 Python 3.10+ 标准库、零第三方依赖（基于 MIT 协议的 `aprilvkuo/AgentFork` 基线 `c285fd7` 扩展，详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)）：

- **`core/triage.py`**：0-Token 按任务复杂度自动分流 `Small / Medium / Large`，小任务就地完成避免冷启动浪费，中/大任务拆分短命 Worker（Scout → Implement → Verify）。
- **`core/orchestrator.py` + `core/skills.py`**：声明式 DAG 工作流调度，支持按阶段挂载 `skills/<name>/SKILL.md` 与 `shared/<project>/decisions.md`（截断有界），统一驱动 `agy` / `claude` / `codex` / `pi` 四类 CLI 适配器。
- **`workflows/blind_research.py`**：多模型并行独立盲研（`blind=True`, `readonly=True`）+ 0-Token 离线验收门禁（完整性、占位符、相对链接、独立性、凭据扫描）。
- **`guards/` & `core/context_guard.py` & `core/auditor.py`**：可插拔 `PreToolUse` / `PostInvocation` 零 Token 护栏——防 4× 自定义子代理计费陷阱、`Secret Guard` 零回显拦截密钥与宿主路径、`Scope Guard` 保护 `protected_paths`、`Context Guard` 在 `180k / 260k` 触发交接与压缩提醒，外加 `systemd/` 5 分钟看门狗定时器。

---

## 4. 零 Token 运维控制面与双投影看板（`dashboard/`）

- **`dashboard/build_master_board.py` + `dashboard/template.html`**：从同一零 CDN HTML 模板生成隔离的私有视图（`0700`，含详细日志与视觉证据）与公开视图（`0755`，仅按白名单字段构建，零自由文本透传）。
- **`dashboard/validate_workspaces.py`**：构建前后双次运行——检查目录权限、体积预算、心跳新鲜度，并对公开产物执行正则 + 受保护 Case ID 泄露扫描（fail-closed；任一步失败立即恢复先前公开文件精确字节）。
- **`dashboard/refresh_loop.py`**：0-Token 周期调度 `sync_train_status` → `watch_trigger` → `build_master_board`。
- **`dashboard/local_preview_hub.py`**：单固定端口本地预览挂载与僵尸 `http.server` 安全审计清理（默认仅绑定 `127.0.0.1:8090`，所有端口与路径均通过环境变量配置）。
