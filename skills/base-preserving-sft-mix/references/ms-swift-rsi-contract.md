# `ms-swift 4.5.2 / 4.6.1` 官方规范 × 源码核验：RSI 数据与训练契约

> **依据**：精读 `ms-swift` 官方文档（`Quick-start`、`Agent-support`、`Custom-dataset`），并与 `ms-swift 4.5.2` / `4.6.1` 容器运行时源码逐条核验。
> **定位**：`ms-swift` 数据与模板真源契约（配合 `rsi/swift_data_gate.py` 执行机器硬验收），确保 SFT → DPO → GRPO 全阶段零格式重构、零静默掩码错位。

---

## 1. RSI 统一标准数据格式（SFT / DPO / KTO / GRPO 同源）

`ms-swift` 标准顶层键：`messages`（必需）、`tools`、`images`、`videos`、`audios`、`objects`、`channel`、`chat_template_kwargs`、`rejected_response` / `rejected_messages` / `rejected_images` / `rejected_tools`、`label`。

### 1.1 SFT（含多模态 Agent 与实时分域监控）
```json
{
  "channel": "3d_multiturn",
  "tools": "[{\"type\": \"function\", \"function\": {\"name\": \"Bash\", \"description\": \"...\", \"parameters\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}, \"required\": [\"command\"]}}}]",
  "messages": [
    {"role": "system", "content": "纯任务指令（不手写 # Tools XML）"},
    {"role": "user", "content": "<image>请构建并渲染目标 3D 场景"},
    {"role": "assistant", "content": "<think>\n简明计划...\n</think>\n", "loss": true},
    {"role": "tool_call", "content": "{\"name\": \"Bash\", \"arguments\": {\"command\": \"ls\"}}", "loss": true},
    {"role": "tool_response", "content": "{\"status\": \"ok\", \"preview\": \"<image>\"}"},
    {"role": "assistant", "content": "<think>\n检查渲染图...\n</think>\n\n已完成交付。", "loss": true}
  ],
  "images": ["/path/to/shared/ref.png", "/path/to/shared/preview.png"]
}
```

- **模型解耦与互斥硬规矩**：
  - 新产出的 RSI 轨迹优先使用**顶层 `tools`（JSON 字符串或列表）+ 干净 `system` + `role="tool_call"` + `role="tool_response"`（与 `"tool"` 等价）**，由 `agent_template`（Qwen3 为 `qwen3_5`）自动拼装，换底座模型时数据零改动；
  - 若导入历史数据集（已在 `messages[0]["content"]` 里烘死了 `# Tools\n...<tools>`），**严禁同时提供顶层 `tools`**（否则 `Qwen3_5AgentTemplate._format_tools` 会重复拼接两遍工具声明）。
- **多模态硬规矩**：`messages` 中 `<image>` 出现次数必须**严格等于** `len(images)`，且每条路径必须为全节点可读的共享盘绝对路径、真实存在且非空；`tool_response` 中原生支持携带 `<image>`。
- **实时分域监控（`--enable_channel_loss true`）**：源码 `swift/megatron/trainers/trainer.py:53-105` 确认 `ms-swift 4.5.2` `MegatronTrainer` 在 `packing=True` 下原生支持按 `"channel"` 字段逐 token 聚合 `loss_<channel>` 并在 DP/CP 间 `all_reduce`。RSI 训练集与验证集**强制每行带 `"channel"`**，开训即带 `--enable_channel_loss true`，训练期实时监控各域学习与过拟合趋势。

### 1.2 演进到 DPO / KTO / GRPO（零重构扩展）
- **Agent DPO**：
  - `rejected_response` 会替换 `messages` 中**最后一条 `user` 消息之后的全部消息**（不能含 `user` 消息）；如果负例调用了工具（如渲染失败/报错后输出错误结论），`rejected_response` **必须显式写出完整 `[tool_call, tool_response, assistant]` 序列**；
  - 使用 `rejected_response` 时 `rejected_images/tools` 默认继承正例；使用 `rejected_messages` 时必须显式传入 `rejected_images/rejected_tools`。
- **KTO**：同 SFT 结构，顶层增加 `"label": true | false`。
- **GRPO**：去掉最后一条 `assistant` 回复；额外顶层字段（如 `case_id`、`solution`、`verify_spec`）会被 GRPO 自动透传给自定义奖励函数 ORM（而 SFT 默认会丢弃未识别额外列）。

---

## 2. `loss` / `loss_scale` / `disable_ignore_empty_think` 源码级优先级表

| 配置项 | 实际生效行为（已核 `ms-swift 4.5.2` 源码） | RSI 规范要求 |
|---|---|---|
| `disable_ignore_empty_think=False`（默认） | 在 `qwen3_thinking` 等混合思考模板下，`template_args.py::_set_loss_scale()` 自动将 `loss_scale="default"` 改为 `default+ignore_empty_think`，屏蔽开头 `<think>\s*</think>\s*` 与 `</think>\s*` 的梯度（置 `-100`），保留后续工具/正文梯度 | **强制保持 `False`**（严禁覆写 `True`） |
| 消息级 `"loss": true / false` | 仅对 `role ∈ {"assistant", "tool_call"}` 生效；优先级高于基础策略（`default/last_round/all`），但 **`+ignore_empty_think` 依然生效** | **RSI 标准控制方式**：历史上下文标 `loss: false`，活跃轮次标 `loss: true` |
| 消息级 `"loss_scale": float` | 优先级**高于** `+ignore_empty_think` 等规则；须配 `--is_binary_loss_scale false` 才保留非 0/1 权重（否则 `true` 会把所有正权重压成 `1.0`） | 常规 SFT 不使用浮点 `loss_scale`；保持 `is_binary_loss_scale=true` |
| **连续并行 `tool_call` 的 `loss`** | `base.py::_preprocess_tool_call()` 合并连续 `tool_call` 为单条 `assistant`，**只保留第一条 `tool_call` 的 `loss`/`loss_scale`** | 同轮 `assistant` 思考段与紧随其后的全部并行 `tool_call` **必须保持完全一致的 `loss` 布尔值** |
| **连续 `assistant` 消息** | `base.py:1310-1320` 将相邻 `assistant` 合并为列表片段并分别保留各自 `loss` | 合法但高风险：严禁出现「前段 `<think>\n\n</think>` + 后段未包裹思考文本」的思考外泄形态 |
| **`chat_template_kwargs`** | `qwen3_thinking` 训练期也会读取 `reasoning_effort` 与 `enable_thinking`（缺省为 `xhigh`） | **禁止全量硬塞 `{"reasoning_effort": "medium"}`**，默认不写或仅按显式实验分档写入，确保对齐线上默认 `xhigh` 口径 |

---

## 3. RSI 自动化数据门禁（两段强制验收）

任何数据在进入 `megatron sft` 前必须依次通过两道自动化门禁：

### Gate 1：零依赖全量静态取证（`swift_data_gate` / `swift-normalize`）
以下任意 P0 缺陷计数 `> 0` 即拦截（不放行训练）：
1. **Schema 与互斥**：`messages` 非空、顶层 `tools` 与 `system` 内硬编码 `# Tools` 互斥、`<image>` 计数等于 `len(images)`、路径存在、`channel` 非空；
2. **并行 `tool_call` 一致性**：同轮连续 `tool_call` 及前置 `assistant` 间无 `loss` 布尔冲突、`tool_call.content` 为合法 JSON 且含 `name`；
3. **思考结构与防外泄**：`open == close <= 1`、非工具轮 `</think>` 后正文非空、0 条 Terminal-Bench `Previous response had warnings:` 思考外泄循环、按桶强制单轮思考上限（全量 0 条 `>8K`）；
4. **代码与内容完整度**：`</think>` 后可见正文 0 条奇数 ` ``` ` 截断残答、0 条未闭合 `<html>`、`math_stem` 通道禁入前端 HTML/CSS；
5. **脏系统/占位/内网隔离**：0 条 `system ∈ {"/think", "/no_think"}`、0 条 `"generating synthetic data"` 元提示、0 条未填 `[xxx]` 占位槽、0 条可训练 `"(no content)"`、0 条以 `<system-reminder>` 开头的 `assistant`、0 条私有内网路径/容器运维日志；
6. **去重、防复读与终态健康**：0 条 80-char n-gram `≥5` 次复读死循环、0 条 `≥4` 连错卡死轨迹、0 条 3D 尾部未恢复报错窗、与冻结评测集 `eval_overlap = 0`；
7. **评测器与作弊泄漏（`C7_FINAL` `oracle_spec_leak`，P0）**：**必须扫描全部消息角色**（`system`/`user`/`assistant`/`tool_call`/`tool`，不可只扫 assistant），精准拦截 `JUDGE_SERVE_`、`webdev_judge_snap`、`from oracle` 规范、`/opt/{test,fix}.patch`、`/tests/test_outputs.py`、`/oracle/structure_gt/`，同时避免误杀 Oracle 数据库/甲骨文等正常文本；
8. **多轮上下文保护与回填纠偏（P0/P1）**：
   - `read_folded_before_trainable_edit`（P0）：多轮 3D/SWE 轨迹中，凡后续可训练 `Edit` 依赖的 `Read(F)` **严禁折叠删源码**（仅允许折叠未编辑死 `Read` 及 `tool`/`user` 内非 `Read` 大日志，即 `safe_dead_read_plus_user_bash`）；
   - `a1_hallucinated_backfill_think`（P0）：上游推理回填产生的 `"user's message is empty... no previous thinking to reproduce"` 幻觉 `<think>` 须按轮置空为 `<think>\n\n</think>`（由 `-100` 掩码），保留有效工具调用；
   - `literal_null_or_interrupted_tail`（P0）：拦截末轮 `[Tool use interrupted]` 与多轮字面 `null`/`None` 残尾；
   - `swe_non_code_or_workbench_row`（P1）：校验 SWE 代码/shell 工具调用时**只扫描 `role="assistant"` 与 `role="tool_call"`**（严禁扫描 `system`，因系统提示词含 `<function=example_function_name>`），并拦截中文企业工作台/行政/客服错标行；
9. **离线 Three.js r180 渲染契约（P0/P1）**：
   - 拦截 `createObjectURL` + JS 模块 / `__threeR160Source` 运行时 Blob 加载器（白名单放行 `GLTFExporter`/JSON/Web Worker）；
   - 拦截已移除 r180 API 与 `/vendor/three/build/three.module.min.js` 断链（离线 harness 仅含 `three.module.js` 与 `three.core.js`，须统一归一化到 `three.module.js`）；
   - **静态源码扫描必配**：部分离线渲染脚本（如 `render_threejs_multiturn.cjs`）会静默将 CDN 映射到本地 vendor，单看渲染通过会漏检外链，必须叠加 `http(s)://` 静态扫描；
10. **四层零泄漏查重与工具键名提醒**：
    - 除冻结评测集外，入池查重必须同步覆盖各公开关联 benchmark（同时比对 `id_exact`/`id_tail`/`slug`/`prompt`/**精确 `ws` 与去注释 `nc` 代码哈希**、`swebench-verified`/`SWE-bench-Live` 跨格式 `(repo, pr)`、HTML UID/哈希，以及历代内部验证集），避免跨代对比失真；
    - 调用 `audit_rules.audit_train_row()` 时读取 **`bucket`** 与 **`rule_severities.keys()`**（而非不存在的 `triage`/`rule_codes`）；最终 `data_manifest.json` 必须同时写入 `data_sha256` 与 `train_sha256` 以支持 `data_qa_harness.py --verify-binding`。

### Gate 2：真实容器 `template.safe_decode()` 逐通道验真
在目标训练镜像（`swift:4.6.1` 或 `swift:4.5.2.muon`）内对最终 `train.jsonl` 每个 `channel` 抽样执行官方调试范式：
```python
template.set_mode('train')
encoded = template.encode(row)
print(template.safe_decode(encoded['input_ids']))
print(template.safe_decode(encoded['labels']))
```
自动化断言：① 空思考 `<think>\n\n</think>\n\n` 位于 `[-100]` 掩码区，紧随其后的代码/动作位于监督区；② 系统提示词无 `/think` 乱拼且与线上默认 `xhigh` 一致；③ `len(encoded['input_ids']) <= max_length`（0 静默截断丢弃）；④ 历史 `loss=false` 轮次全为 `-100`，活跃轮次 `<think>`、`</think>`、`<tool_call>` 与 `<|im_end|>` 均完整参与梯度。
