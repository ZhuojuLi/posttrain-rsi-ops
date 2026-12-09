# Code Corpus SFT Refinery：10 条实战避坑与基准经验

以下经验提炼自大规模科研代码题库全链路清洗、多模型筛毒、高思考蒸馏与跨家族验收实测，迁移新代码题库时严禁重踩。

---

## 1. 多模型“关思考”参数兼容陷阱与并发护栏

1. **必须显式确认 `reasoning_tokens == 0`**：
   - 在不同 OpenAI 兼容网关 / 推理引擎后端下，部分模型在 `chat_template_kwargs={"enable_thinking": false}` 或 `/v1/messages` 协议下仍会残留隐式思考，显著拖慢吞吐并吃光 `max_tokens`。
   - 对接新网关时，先用 5 条样本核实 `usage.completion_tokens_details.reasoning_tokens == 0`：Chat Completions 网关常见有效写法为 `thinking={"type": "disabled"}` 或 `chat_template_kwargs={"enable_thinking": false}`；Responses API 常见写法为 `reasoning={"effort": "none"}`。
2. **异构模型按成本/纯度阶梯分工，严禁全量拿昂贵高延迟模型扫数**：
   - **初筛主力（快模型关思考）**：吞吐高（可达 `~30 req/s`），全量扫 3.5K 错题仅 ~2 分钟，切出 **Tier 1（干净执行/编译/超时失败，实测纯度 82–87%）** 与 **Tier 2（干净逻辑/数值错）**。
   - **防过筛捞回（强模型关思考）**：在 60 题人工黄金基准上 `v2` 独立三轴审计可达 **90.2%** SFT 总准；用来复扫初筛淘汰池时可确认 **94.3%** 淘汰共识并精准捞回 ~5.6% 漏杀真短板（并发宜控制在 `<=20` 并配 429 指数退避）。
   - **鹰眼抽审官（Responses API `effort=none`）**：毒题召回最高（**96.2%**），但延迟与固定提示词 token 开销高；**仅作 300–400 题分桶纯度抽审**，不作全量初筛；遇超长代码触发 HTTP 400 时自动切换紧凑裁剪模式重试 1 次。

---

## 2. 10 条必守红线（每一条都对应真实踩坑根因）

1. **离线科学计算沙盒替代裸镜像**：`python:3.12-slim` 缺全部科学库；一次性构建含 `numpy/scipy/matplotlib/pandas/sklearn/sympy/networkx/seaborn/skimage/statsmodels/h5py` 等的离线镜像可覆盖绝大多数科研代码脚本。
2. **13-gram 去污防公式误杀**：Lennard-Jones / Velocity Verlet 等标准 LaTeX 物理公式容易凑出 13 个 ASCII 词；去污后必须审核 Top matched 13-grams，避免误杀数百条干净物理好题。
3. **裁切合成题面开场前言**：合成数据集约 **9.2%** 在 `## Problem Description` 之前残留 `"Let's craft a problem inspired by the provided snippet..."` 等合成器前言，必须在 Stage 1 或 Stage 7 导出前剥离。
4. **学生扫题禁止盲目开 `xhigh` + 阻塞请求**：20 题探针实测 `xhigh` 单题均耗 ~30K token 并易触发 420s 超时；诊断扫题优先 `medium` + SSE 流式 + 轮询交错分配多端点。
5. **严禁截断裁判输入 & 裸正则提符号**：
   - `[:9000]` 截断会误杀完整长代码；必须全代码无截断、双边（原判对/错）重判；
   - 裸 `\bSym\b` 正则把题面普通词 `Simulation`/`Condition`/`potential` 当必填类名，会导致 `wrong_signature_or_spec` 误杀率高达 **78.2%**；必须限定反引号 `` `Sym` `` 或显式 `def/class` 上下文。
6. **沙盒并发上限 `--sandbox-jobs 24`**：过高并发（如 80 workers）会制造 CPU 争抢，导致独跑仅 `0.5s` 的全向量化脚本触发 15s 假超时。
7. **绝不拿原题库 `label.py` 验教师 SFT 答案**：合成题库高比例参考 Label 本身带物理反号/发散/跳过优化等 Bug；验收必须基于「沙盒退出码 0 + 跨家族独立对照 `problem_description` 核验」。
8. **临时独占卡算力验完即关**：独立推理实例在完成批量校验后须立刻关闭释放，严禁长期挂机占卡。
9. **品牌词卫生门控不可省**：实测部分教师模型在 **~5.4%** 已验通样本的 `reasoning_content` 中仍会自称第三方模型品牌（如 `"As ChatGPT..."`）；必须正则拦截并分流至 `brand_leak_recoverable.jsonl`（可重采回收，不丢弃、不混入真失败池）。
10. **`transformers` v5 `apply_chat_template` 测长陷阱**：`tokenize=True` 返回含 2 个键的 `BatchEncoding` 字典，`len(res)` 恒等于 `2`！必须解包 `res["input_ids"] if hasattr(res, "keys") else res`，并断言 `tokenize=False` 正确渲染 `<think>` 块。
